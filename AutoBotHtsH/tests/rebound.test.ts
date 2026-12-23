/*
 * Update log
 * - [2026-11-21] type=test - Rebound detector (shared/rebound.ts), replay (shared/reboundReplay.ts) and watcher (main/reboundPoller.ts):
 *   reference case 448900 한국피아이엠 2026-11-20 (tests/rebound_448900_20261120.csv, 1-minute KRX + NXT bars of 11-19 and 11-20 from
 *   the app's chart cache) - detected inside 14:40 ~ 14:58 and never in the falling stretch 13:00 ~ 14:35; indicator values at the
 *   detected bar re-computed here from their definitions; plunge / crossing / angle / session helpers; config merge; the watcher's
 *   pass with a fake backend and clock (completed bars only, cooldown, CSV, a failing symbol does not stop the pass)
 * - [2026-11-24] type=test - CSV with the lower highs columns (38), an old-layout day file left alone (rows go to _2.csv)
 * - [2026-12-14] type=test - CSV with the lower lows columns (47)
 * - [2026-12-14] type=test - (Codex 66) lowerLow.block in the live watcher: 465480 2026-12-11 12:31 (tests/rebound_465480_20261211.csv)
 *   logged with alerted 0 / suppressed lower_low and no popup; it starts no cooldown - 12:32 with the block off is alerted
 */

import { describe, expect, it, vi, beforeAll, afterAll } from 'vitest';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, utimesSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const userData = mkdtempSync(join(tmpdir(), 'rebound-test-'));
vi.mock('electron', () => ({ app: { getPath: () => userData }, BrowserWindow: class {}, screen: {}, shell: { beep: () => undefined } }));

import { completedBars, detectRebound, findPlunge, inEdge, lastCrossUp, plungeFall, maAngle, mergeConfig, msToNextPoll, REBOUND_DEFAULTS, sessionOf, tabCodes, type ReboundConfig } from '../src/shared/rebound';
import { applySets, barsToCsv, main, parseBars, replay } from '../src/shared/reboundReplay';
import { ReboundWatcher, sampleAlert, configPath } from '../src/main/reboundPoller';
import { alertHtml, csvRow, logDetection, type AlertInfo } from '../src/main/reboundAlert';
import type { Bar } from '../src/shared/price';
import type { MarketBackend } from '../src/shared/market';

const FIXTURE = join(__dirname, 'rebound_448900_20261120.csv');
const ref = parseBars(readFileSync(FIXTURE, 'utf8'));
const KST = 9 * 3600000;
const at = (hm: string, date = '20261120') => Date.UTC(+date.slice(0, 4), +date.slice(4, 6) - 1, +date.slice(6, 8), +hm.slice(0, 2), +hm.slice(3, 5)) - KST;
const hm = (t: number) => new Date(t + KST).toISOString().slice(11, 16);
const upTo = (t: number) => ref.filter((b) => b.t <= t);

afterAll(() => rmSync(userData, { recursive: true, force: true }));

describe('reference case 448900 2026-11-20', () => {
  const rows = replay(ref, REBOUND_DEFAULTS, at('13:00'), at('15:20'));
  const hits = rows.filter((r) => r.res.hit).map((r) => hm(r.t));

  it('is detected inside 14:40 ~ 14:58', () => {
    expect(hits.some((h) => h >= '14:40' && h <= '14:58')).toBe(true);
    expect(hits[0]).toBe('14:55');
  });

  it('is not detected in the falling stretch 13:00 ~ 14:35', () => {
    expect(hits.filter((h) => h <= '14:35')).toEqual([]);
    // not even the required conditions alone
    expect(rows.filter((r) => r.res.required && hm(r.t) <= '14:35')).toEqual([]);
  });

  it('alerts once - later detections fall into the cooldown', () => {
    expect(rows.filter((r) => r.alert).map((r) => hm(r.t))).toEqual(['14:55']);
  });

  it('finds the 14:33 plunge bar and reports every condition at 14:55', () => {
    const r = detectRebound(upTo(at('14:55')));
    expect(r.hit).toBe(true);
    expect(hm(r.snap.plungeT)).toBe('14:33');
    expect(r.snap.plungeLow).toBe(38000);
    expect(Object.values(r.conds).every((c) => c.ok)).toBe(true);
    expect(r.score).toBe(2); // [2026-12-06] 반등 구간 거래량 감소 (volDry) removed, minScore 3 -> 2
    expect(r.bonus.adxTurn.ok && r.bonus.bbSqueeze.ok).toBe(true);
    expect(r.snap.vwapPct).toBeLessThan(0); // still under VWAP: shown, not a condition
  });

  it('15:00 is no longer detected: RSI is under its signal on that bar (requireCurrentAbove)', () => {
    expect(hits).toEqual(['14:55', '15:05']);
    const r = detectRebound(upTo(at('15:00')));
    expect(r.conds.rsi.ok).toBe(false);
    expect(r.conds.rsi.note).toContain('현재 봉은 시그널 아래');
    const loose = applySets(REBOUND_DEFAULTS, ['requireCurrentAbove=false']);
    expect(detectRebound(upTo(at('15:00')), loose).hit).toBe(true);
  });

  it('session edges: a bar in the last minutes is not detected, a plunge bar there does not count', () => {
    // with the window stretched over 14:55 the same bar is "edge": required conditions still hold, no detection
    const wide = applySets(REBOUND_DEFAULTS, ['edge.closeMin=40']);
    const r = detectRebound(upTo(at('14:55')), wide);
    expect(r.required && r.score >= 2 && r.edge && !r.hit).toBe(true);
    // the KRX window ending right after the 14:33 plunge bar: it is an edge bar, so there is no plunge any more
    const cut = mergeConfig({ ...REBOUND_DEFAULTS, sessions: { ...REBOUND_DEFAULTS.sessions, krx: ['09:00', '14:40'], nxtAfter: null } });
    expect(detectRebound(upTo(at('14:55')), cut).conds.plunge.ok).toBe(false);
  });

  it('a crash is not judged: a fall into the plunge bar deeper than plunge.maxFallPct fails condition A', () => {
    const r = detectRebound(upTo(at('14:55')));
    expect(r.snap.plungeFallPct).toBeCloseTo((38000 / 39050 - 1) * 100, 6); // high of the 60 bars up to 14:33 -> its low
    expect(r.conds.plunge.note).toContain('낙폭 -2.7%');
    const tight = detectRebound(upTo(at('14:55')), applySets(REBOUND_DEFAULTS, ['plunge.maxFallPct=2']));
    expect(tight.conds.plunge.ok).toBe(false);
    expect(tight.conds.plunge.note).toContain('급락 과대');
    expect(tight.hit).toBe(false);
    expect(detectRebound(upTo(at('14:55')), applySets(REBOUND_DEFAULTS, ['plunge.maxFallPct=0'])).hit).toBe(true); // 0 = no limit
  });

  it('the original thresholds (angle 15, 4 of 5 bars, ADX low within 3 bars) fire only after the window', () => {
    const strict = applySets(REBOUND_DEFAULTS, ['angle.min=15', 'recentMin=4', 'bonus.adxTroughBars=3']);
    const h = replay(ref, strict, at('13:00'), at('15:20')).filter((r) => r.res.hit).map((r) => hm(r.t));
    expect(h.filter((x) => x <= '14:58')).toEqual([]);
  });
});

describe('indicator values at the detected bar, from their definitions', () => {
  const bars = upTo(at('14:55'));
  const c = bars.map((b) => b.c);
  const n = c.length;
  const s = detectRebound(bars).snap;

  it('MA5 / MA20 and the MA5 angle', () => {
    const mean = (k: number, end = n) => c.slice(end - k, end).reduce((a, b) => a + b, 0) / k;
    expect(s.ma5).toBeCloseTo(mean(5), 9);
    expect(s.ma20).toBeCloseTo(mean(20), 9);
    const prev = mean(5, n - 3);
    expect(s.angle).toBeCloseTo((Math.atan((((mean(5) - prev) / prev) * 100) / 3 * 10) * 180) / Math.PI, 9);
  });

  it('RSI(14), chart method: gains / (gains + losses) of the last 14 changes', () => {
    let g = 0;
    let l = 0;
    for (let i = n - 14; i < n; i++) {
      const d = c[i] - c[i - 1];
      if (d > 0) g += d;
      else l -= d;
    }
    expect(s.rsi).toBeCloseTo((100 * g) / (g + l), 9);
  });

  it('MACD(12, 26, 9) with recursive EMAs', () => {
    const ema = (x: number[], span: number) => {
      const a = 2 / (span + 1);
      const out = [x[0]];
      for (let i = 1; i < x.length; i++) out.push(a * x[i] + (1 - a) * out[i - 1]);
      return out;
    };
    const m = ema(c, 12).map((v, i) => v - ema(c, 26)[i]);
    const sig = ema(m, 9);
    expect(s.macd).toBeCloseTo(m[n - 1], 6);
    expect(s.macdSignal).toBeCloseTo(sig[n - 1], 6);
    expect(s.macdOsc).toBeCloseTo(m[n - 1] - sig[n - 1], 6);
  });

  it('VWAP restarts with the day', () => {
    const day = bars.filter((b) => b.t >= at('00:00'));
    const pv = day.reduce((a, b) => a + b.c * b.v, 0);
    const v = day.reduce((a, b) => a + b.v, 0);
    expect(s.vwap).toBeCloseTo(pv / v, 6);
  });

  it('Wilder variant differs and stays selectable', () => {
    const w = detectRebound(bars, applySets(REBOUND_DEFAULTS, ['indicator.rsiMethod=wilder', 'indicator.adxMethod=wilder'])).snap;
    expect(Math.abs(w.rsi - s.rsi)).toBeGreaterThan(0.5);
    expect(w.macd).toBeCloseTo(s.macd, 9);
  });
});

describe('helpers', () => {
  const bar = (t: number, o: number, h: number, l: number, c: number, v: number): Bar => ({ t: t * 60000, o, h, l, c, v });
  const flat = (k: number, px = 10000, v = 100) => Array.from({ length: k }, (_, i) => bar(i, px, px, px, px, v));

  it('maAngle: 0.1 % per bar with k = 10 is 45 degrees', () => {
    const ma = [100, 100.1, 100.2, 100.3];
    expect(maAngle(ma, 3, 10)[3]).toBeCloseTo(45, 6);
    expect(Number.isNaN(maAngle(ma, 3, 10)[2])).toBe(true);
    expect(maAngle([100, 100, 100, 99.7], 3, 10)[3]).toBeCloseTo(-45, 6);
  });

  it('lastCrossUp: the latest crossing inside the range', () => {
    const a = [1, 1, 3, 1, 3, 3];
    const b = [2, 2, 2, 2, 2, 2];
    expect(lastCrossUp(a, b, 0, 5)).toBe(4);
    expect(lastCrossUp(a, b, 0, 3)).toBe(2);
    expect(lastCrossUp(a, b, 5, 5)).toBe(-1);
  });

  it('findPlunge: a drop on 3x volume whose low holds', () => {
    const bars = flat(70);
    bars.push(bar(70, 10000, 10000, 9880, 9900, 400)); // -1 %, 4x volume
    bars.push(bar(71, 9900, 9950, 9900, 9950, 100));
    expect(findPlunge(bars, REBOUND_DEFAULTS)).toBe(70);
    // a later bar undercuts the low: no longer the bottom
    expect(findPlunge([...bars, bar(72, 9950, 9950, 9870, 9900, 100)], REBOUND_DEFAULTS)).toBe(-1);
    // thin volume: not a plunge
    const thin = flat(70);
    thin.push(bar(70, 10000, 10000, 9880, 9900, 200));
    expect(findPlunge(thin, REBOUND_DEFAULTS)).toBe(-1);
    // out of the 40-bar window
    expect(findPlunge([...bars, ...Array.from({ length: 45 }, (_, i) => bar(72 + i, 9950, 9950, 9950, 9950, 100))], REBOUND_DEFAULTS)).toBe(-1);
  });

  it('plungeFall: highest high of the window up to the bar -> its low', () => {
    const bars = [bar(0, 100, 120, 100, 110, 1), bar(1, 110, 110, 100, 100, 1), bar(2, 100, 100, 90, 95, 1)];
    expect(plungeFall(bars, 2, 60)).toBeCloseTo(-25, 9); // 120 -> 90
    expect(plungeFall(bars, 2, 2)).toBeCloseTo((90 / 110 - 1) * 100, 9); // the 120 high is outside a 2-bar window
    expect(plungeFall(bars, 0, 60)).toBeCloseTo((100 / 120 - 1) * 100, 9);
  });

  it('findPlunge: a long lower wick counts, a tiny one does not', () => {
    const wick = flat(70);
    wick.push(bar(70, 10000, 10000, 9900, 9990, 400)); // wick 90 vs body 10, 0.9 % of the price
    expect(findPlunge(wick, REBOUND_DEFAULTS)).toBe(70);
    const tiny = flat(70);
    tiny.push(bar(70, 10000, 10000, 9990, 10000, 400)); // 0.1 % wick on a doji
    expect(findPlunge(tiny, REBOUND_DEFAULTS)).toBe(-1);
  });

  it('too few bars: nothing is judged', () => {
    const r = detectRebound(flat(50));
    expect(r.hit).toBe(false);
    expect(r.skip).toContain('50');
  });

  it('sessionOf: KRX hours, NXT pre / after market, rest', () => {
    const c = REBOUND_DEFAULTS;
    expect(sessionOf(c, at('09:00'))).toBe('krx');
    expect(sessionOf(c, at('15:30'))).toBe('krx');
    expect(sessionOf(c, at('08:10'))).toBe('nxt');
    expect(sessionOf(c, at('18:00'))).toBe('nxt');
    expect(sessionOf(c, at('08:55'))).toBe(null);
    expect(sessionOf(c, at('20:01'))).toBe(null);
    expect(sessionOf(c, at('10:00', '20261121'))).toBe(null); // Saturday
    const noNxt = mergeConfig({ sessions: { nxtPre: null, nxtAfter: null } });
    expect(sessionOf(noNxt, at('18:00'))).toBe(null);
  });

  it('inEdge: first / last 15 minutes of each session window', () => {
    const c = REBOUND_DEFAULTS;
    expect([inEdge(c, at('09:00')), inEdge(c, at('09:14')), inEdge(c, at('09:15'))]).toEqual([true, true, false]);
    // [2026-12-06] KRX: the last 15 minutes count back from 15:20 (end of continuous trading); the 15:20 - 15:30 auction is edge too
    expect([inEdge(c, at('15:05')), inEdge(c, at('15:06')), inEdge(c, at('15:15')), inEdge(c, at('15:20')), inEdge(c, at('15:30'))]).toEqual([false, true, true, true, true]);
    expect(inEdge(applySets(c, ['edge.closeMin=0']), at('15:25'))).toBe(true);
    expect([inEdge(c, at('08:20')), inEdge(c, at('15:42')), inEdge(c, at('16:00')), inEdge(c, at('19:50'))]).toEqual([false, true, false, true]);
    // [2026-11-23] NXT pre-market 08:00 - 08:50: its own edges, 5 / 5 minutes
    expect([inEdge(c, at('08:00')), inEdge(c, at('08:04')), inEdge(c, at('08:05')), inEdge(c, at('08:45')), inEdge(c, at('08:46')), inEdge(c, at('08:50'))]).toEqual([true, true, false, false, true, true]);
    expect(inEdge(applySets(c, ['edge.preOpenMin=15']), at('08:10'))).toBe(true);
    expect(inEdge(applySets(c, ['edge.openMin=0', 'edge.closeMin=0']), at('09:00'))).toBe(false);
  });

  it('completedBars drops the running minute only', () => {
    const bars = [bar(10, 1, 1, 1, 1, 1), bar(11, 1, 1, 1, 1, 1), bar(12, 1, 1, 1, 1, 1)];
    expect(completedBars(bars, 12 * 60000 + 2000).map((b) => b.t / 60000)).toEqual([10, 11]);
    expect(completedBars(bars, 13 * 60000 + 2000)).toHaveLength(3);
  });

  it('msToNextPoll: a few seconds after the next minute', () => {
    expect(msToNextPoll(60000 * 5 + 30000, 2)).toBe(32000);
    expect(msToNextPoll(60000 * 5, 2)).toBe(2000);
    expect(msToNextPoll(60000 * 5 + 1900, 2)).toBe(60100); // too close: the minute after
  });

  it('tabCodes: the tab by name, case ignored; null when missing', () => {
    const g = [{ name: '관심 1', codes: ['005930'] }, { name: ' test ', codes: ['448900', '448900', 'bad', '000660'] }];
    expect(tabCodes(g, 'TEST')).toEqual(['448900', '000660']);
    expect(tabCodes(g, 'none')).toBe(null);
  });

  it('mergeConfig: popup hold time defaults to 5 s and preserves saved preferences', () => {
    expect(mergeConfig({}).alert.autoCloseSec).toBe(5);
    expect(mergeConfig({ alert: { autoCloseSec: 0 } }).alert.autoCloseSec).toBe(0);
    expect(mergeConfig({ alert: { autoCloseSec: 25 } }).alert.autoCloseSec).toBe(25);
    expect(mergeConfig({ alert: { autoCloseSec: Number.NaN } }).alert.autoCloseSec).toBe(5);
  });

  it('mergeConfig: wrong types and unknown keys fall back to the defaults', () => {
    const c = mergeConfig({ tab: 'ABC', lookback: 'x', angle: { min: 20, extra: 1 }, indicator: { rsiMethod: 'nope' }, sessions: { krx: ['9', 'x'] }, junk: 1 });
    expect(c.tab).toBe('ABC');
    expect(c.lookback).toBe(REBOUND_DEFAULTS.lookback);
    expect(c.angle).toEqual({ ...REBOUND_DEFAULTS.angle, min: 20 });
    expect(c.indicator.rsiMethod).toBe(REBOUND_DEFAULTS.indicator.rsiMethod);
    expect(c.sessions.krx).toEqual(REBOUND_DEFAULTS.sessions.krx);
    expect((c as unknown as Record<string, unknown>).junk).toBeUndefined();
    expect(mergeConfig(undefined)).toEqual(REBOUND_DEFAULTS);
  });
});

describe('replay files and CLI', () => {
  it('CSV and chart-cache JSON parse to the same bars', () => {
    const some = ref.slice(0, 50);
    expect(parseBars(barsToCsv(some))).toEqual(some);
    expect(parseBars(JSON.stringify({ bars: some }))).toEqual(some);
    expect(parseBars('t,o,h,l,c,v\n60000,1,2,0,1,5\nbad,row\n')).toEqual([{ t: 60000, o: 1, h: 2, l: 0, c: 1, v: 5 }]);
  });

  it('main() lists the detection of the reference file', () => {
    const out: string[] = [];
    expect(main([FIXTURE, '--date', '20261120', '--from', '13:00', '--to', '15:20'], (s) => out.push(s))).toBe(0);
    expect(out.some((l) => l.startsWith('14:55 감지(알림)'))).toBe(true);
    expect(out[out.length - 1]).toBe('감지 2봉, 알림 1회');
    expect(main([], () => undefined)).toBe(2);
    expect(() => applySets(REBOUND_DEFAULTS, ['no.such=1'])).toThrow();
  });
});

describe('alert text', () => {
  const a: AlertInfo = { ...sampleAlert(REBOUND_DEFAULTS), name: '<b>A&B</b>, "x"' };

  it('popup HTML escapes the name and carries no script', () => {
    const h = alertHtml(a, 3);
    expect(h).toContain('&lt;b&gt;A&amp;B&lt;/b&gt;');
    expect(h).not.toContain('<script');
    expect(h).toContain('https://rebound.invalid/open/000000');
    expect(h).toContain('VWAP 대비');
  });

  it('CSV row keeps its columns whatever the name holds', () => {
    // [2026-11-24] 30 -> 38: lower_high, lh_h1_time, lh_h1, lh_h2_time, lh_h2, lh_hc, lh_div, suppressed
    // [2026-11-25] 38 -> 40: kind, setup_note
    // [2026-11-27] 40 -> 41: vwap_hold_bars
    // [2026-12-14] 41 -> 47: lower_low, ll_l1_time, ll_l1, ll_l2_time, ll_l2, ll_lc
    expect(csvRow(a, true).split(',')).toHaveLength(47);
    expect(csvRow(a, true).split(',').slice(38, 40)).toEqual(['classic', '']);
    expect(csvRow(a, false).split(',')[4]).toBe('0');
    const lh: AlertInfo = { ...a, res: { ...a.res, lowerHigh: { state: 'lh', h1t: a.res.snap.t - 1800000, h1: 39050, h2t: a.res.snap.t - 900000, h2: 38800, hc: 38700, div: false, blocked: true, note: 'x' } } };
    expect(csvRow(lh, false, 'lower_high').split(',').slice(30, 38)).toEqual(['lh', hm(a.res.snap.t - 1800000), '39050', hm(a.res.snap.t - 900000), '38800', '38700', '0', 'lower_high']);
    const ll: AlertInfo = { ...a, res: { ...a.res, lowerLow: { state: 'll', l1t: a.res.snap.t - 1800000, l1: 38500, l2t: a.res.snap.t - 900000, l2: 38300, lc: 38000, blocked: true, note: 'x' } } };
    expect(csvRow(ll, false, 'lower_low').split(',').slice(37)).toEqual(['lower_low', 'classic', '', '', 'll', hm(a.res.snap.t - 1800000), '38500', hm(a.res.snap.t - 900000), '38300', '38000']);
  });

  it('[2026-11-24] a day file in the old layout is left alone - new rows go to detections_YYYYMMDD_2.csv', () => {
    const dir = join(userData, 'rebound');
    mkdirSync(dir, { recursive: true });
    const old = join(dir, 'detections_20261121.csv');
    const oldText = '﻿detected_at,bar_time\r\nx,y\r\n';
    writeFileSync(old, oldText, 'utf8');
    const day = Date.UTC(2026, 10, 21, 1, 0); // 10:00 KST
    logDetection({ ...a, at: day }, true);
    logDetection({ ...a, at: day + 60000 }, false, 'lower_high');
    expect(readFileSync(old, 'utf8')).toBe(oldText);
    const rows = readFileSync(join(dir, 'detections_20261121_2.csv'), 'utf8').trim().split('\r\n');
    expect(rows).toHaveLength(3);
    expect(rows[0].replace(/^﻿/, '').split(',').slice(-11)).toEqual(['lh_div', 'suppressed', 'kind', 'setup_note', 'vwap_hold_bars', 'lower_low', 'll_l1_time', 'll_l1', 'll_l2_time', 'll_l2', 'll_lc']);
    expect(rows[2].split(',').at(-10)).toBe('lower_high');
    // (Codex) _2 in another layout too -> _3; an empty _2 gets the header
    writeFileSync(join(dir, 'detections_20261122.csv'), oldText, 'utf8');
    writeFileSync(join(dir, 'detections_20261122_2.csv'), oldText, 'utf8');
    logDetection({ ...a, at: day + 86400000 }, true);
    expect(readFileSync(join(dir, 'detections_20261122_2.csv'), 'utf8')).toBe(oldText);
    expect(readFileSync(join(dir, 'detections_20261122_3.csv'), 'utf8').split('\r\n')).toHaveLength(3);
    writeFileSync(join(dir, 'detections_20261123.csv'), oldText, 'utf8');
    writeFileSync(join(dir, 'detections_20261123_2.csv'), '', 'utf8');
    logDetection({ ...a, at: day + 2 * 86400000 }, true);
    expect(readFileSync(join(dir, 'detections_20261123_2.csv'), 'utf8').replace(/^﻿/, '').startsWith('detected_at,bar_time,code')).toBe(true);
  });
});

describe('watcher pass', () => {
  let clock = at('14:56') + 2000;
  const alerts: AlertInfo[] = [];
  const logs: string[] = [];
  const calls: string[] = [];
  const backend = {
    kind: 'kis',
    chart: async (req: { code: string }) => {
      calls.push(req.code);
      if (req.code === '000001') throw new Error('EGW00201 초당 거래건수 초과');
      // what KIS would return at `clock`: every bar started so far, the running minute included
      return { bars: ref.filter((b) => b.t <= clock), name: '한국피아이엠' };
    },
    quote: async () => ({ code: '448900', price: 41000, change: -950, changePct: -2.41, sign: '5' }),
  } as unknown as MarketBackend;
  let current: MarketBackend | null = backend;
  const watcher = new ReboundWatcher({
    backend: () => current,
    master: { get: () => undefined, nxtKnown: false },
    log: (l) => logs.push(l),
    alert: (a) => alerts.push(a),
    status: () => undefined,
    now: () => clock,
  });
  const writeTab = (name: string, codes: string[]) => {
    mkdirSync(join(userData, 'watchlist'), { recursive: true });
    writeFileSync(join(userData, 'watchlist', 'watchlist.json'), JSON.stringify({ groups: [{ id: 'g1', name, codes }], imported: {} }));
  };
  const setCfg = (over: Partial<ReboundConfig>) => {
    mkdirSync(join(userData, 'rebound'), { recursive: true });
    const cfg = mergeConfig({ ...REBOUND_DEFAULTS, poll: { ...REBOUND_DEFAULTS.poll, gapMs: 0, backoffMs: 1, tabReloadSec: 0 }, ...over });
    writeFileSync(configPath(), JSON.stringify(cfg));
    stamp += 10; // a modification time the watcher has not seen (two writes can land in the same file-system tick)
    utimesSync(configPath(), stamp, stamp);
    return Promise.resolve();
  };
  let stamp = Math.floor(Date.now() / 1000) + 100;
  const csv = () => readFileSync(join(userData, 'rebound', 'detections_20261120.csv'), 'utf8').trim().split('\r\n');

  beforeAll(async () => {
    writeTab('TEST', ['000001', '448900']);
    await setCfg({});
  });

  it('writes the default config on first use', () => {
    rmSync(configPath());
    watcher.loadConfig();
    expect(mergeConfig(JSON.parse(readFileSync(configPath(), 'utf8')))).toEqual(REBOUND_DEFAULTS);
    return setCfg({});
  });

  it('saveConfig (settings dialog): written merged over the defaults, a bad value falls back, used at once', async () => {
    const before = watcher.config;
    const got = watcher.saveConfig({ ...before, tab: 'ABC', angle: { ...before.angle, min: 'x' }, alert: { ...before.alert, cooldownMin: 45 } });
    expect(got.tab).toBe('ABC');
    expect(got.angle.min).toBe(REBOUND_DEFAULTS.angle.min);
    expect(got.alert.cooldownMin).toBe(45);
    expect(mergeConfig(JSON.parse(readFileSync(configPath(), 'utf8')))).toEqual(got);
    expect(watcher.config).toEqual(got);
    expect(watcher.status.tab).toBe('ABC');
    expect(watcher.saveConfig({ ...got, enabled: false }).enabled).toBe(false);
    expect(watcher.status).toMatchObject({ enabled: false, state: 'off' });
    await setCfg({}); // back to the test config
    watcher.loadConfig();
  });

  it('14:56:02 - the 14:55 bar is judged, one popup; the failing symbol is retried and skipped', async () => {
    await watcher.tick();
    expect(alerts).toHaveLength(1);
    expect(alerts[0].code).toBe('448900');
    expect(hm(alerts[0].res.snap.t)).toBe('14:55'); // not the running 14:56 bar
    expect(alerts[0].changePct).toBe(-2.41);
    expect(calls.filter((c) => c === '000001')).toHaveLength(REBOUND_DEFAULTS.poll.retries);
    expect(watcher.status).toMatchObject({ state: 'run', codes: 2, judged: 1, failed: 1, alerts: 1 });
    expect(csv()).toHaveLength(2);
    expect(csv()[1].split(',').slice(1, 6)).toEqual(['14:55', '448900', '한국피아이엠', '1', '2']);
  });

  it('the same minute again: nothing new is judged', async () => {
    await watcher.tick();
    expect(alerts).toHaveLength(1);
    expect(watcher.status.judged).toBe(0);
  });

  it('15:01:02 - detected again but inside the cooldown: logged, no popup', async () => {
    clock = at('15:01') + 2000;
    await watcher.tick();
    expect(alerts).toHaveLength(1);
    expect(csv()).toHaveLength(2); // 15:00 is not a detection (RSI under its signal on that bar)
    clock = at('15:06') + 2000;
    await watcher.tick();
    expect(alerts).toHaveLength(1);
    expect(csv()).toHaveLength(3);
    expect(csv()[2].split(',').slice(1, 5)).toEqual(['15:05', '448900', '한국피아이엠', '0']);
    expect(csv()[2].split(',')[37]).toBe('cooldown'); // [2026-11-24] why it was not alerted
  });

  it('rests outside the sessions, waits for a login, reports a missing tab, can be switched off', async () => {
    const n = calls.length;
    clock = at('20:30') + 2000;
    await watcher.tick();
    expect(watcher.status.state).toBe('rest');
    clock = at('15:07') + 2000;
    current = null;
    await watcher.tick();
    expect(watcher.status.state).toBe('login');
    current = backend;
    writeTab('다른 탭', ['448900']);
    await watcher.tick();
    expect(watcher.status.state).toBe('notab');
    watcher.setEnabled(false);
    await watcher.tick();
    expect(watcher.status).toMatchObject({ enabled: false, state: 'off' });
    expect(calls.length).toBe(n);
    expect(JSON.parse(readFileSync(configPath(), 'utf8')).enabled).toBe(false);
    expect(existsSync(configPath())).toBe(true);
  });
});

// [2026-11-24] lowerHigh.block in the live watcher: a blocked detection is logged (alerted 0, suppressed lower_high), no popup, and it
// does not start the cooldown - the next detection of the symbol that passes is alerted even within 30 minutes
describe('watcher pass - lower highs blocked', () => {
  let clock = at('14:56') + 2000;
  const alerts: AlertInfo[] = [];
  const backend = {
    kind: 'kis',
    chart: async () => ({ bars: ref.filter((b) => b.t <= clock), name: '한국피아이엠' }),
    quote: async () => ({ code: '448900', price: 41000, change: -950, changePct: -2.41, sign: '5' }),
  } as unknown as MarketBackend;
  const watcher = new ReboundWatcher({ backend: () => backend, master: { get: () => undefined, nxtKnown: false }, log: () => undefined, alert: (a) => alerts.push(a), status: () => undefined, now: () => clock });
  let stamp = Math.floor(Date.now() / 1000) + 10000;
  const setLh = (lh: Partial<ReboundConfig['lowerHigh']>) => {
    const cfg = mergeConfig({ ...REBOUND_DEFAULTS, poll: { ...REBOUND_DEFAULTS.poll, gapMs: 0, backoffMs: 1, tabReloadSec: 0 }, lowerHigh: { ...REBOUND_DEFAULTS.lowerHigh, ...lh } });
    mkdirSync(join(userData, 'rebound'), { recursive: true });
    writeFileSync(configPath(), JSON.stringify(cfg));
    stamp += 10;
    utimesSync(configPath(), stamp, stamp);
  };
  // data rows only (no header), [] before the first one - the test does not lean on the CSV of the tests before it
  const rows = () => {
    const f = join(userData, 'rebound', 'detections_20261120.csv');
    return existsSync(f) ? readFileSync(f, 'utf8').trim().split('\r\n').slice(1) : [];
  };
  const mkWatcher = () =>
    new ReboundWatcher({ backend: () => backend, master: { get: () => undefined, nxtKnown: false }, log: () => undefined, alert: (a) => alerts.push(a), status: () => undefined, now: () => clock });

  it('suppresses below-VWAP and unavailable quotes, then alerts at VWAP without a cooldown', async () => {
    mkdirSync(join(userData, 'watchlist'), { recursive: true });
    writeFileSync(join(userData, 'watchlist', 'watchlist.json'), JSON.stringify({ groups: [{ id: 'g1', name: 'TEST', codes: ['448900'] }], imported: {} }));
    setLh({ block: false });
    clock = at('14:56') + 2000;
    const vwap = detectRebound(upTo(at('14:55'))).snap.vwap;
    const quote = vi.spyOn(backend, 'quote');
    const base = await backend.quote('448900');
    try {
      for (const reason of ['below_vwap', 'quote_unavailable']) {
        if (reason === 'below_vwap') quote.mockResolvedValueOnce({ ...base, price: vwap - 1 });
        else quote.mockRejectedValueOnce(new Error('quote failed'));
        const blockedWatcher = mkWatcher();
        const n = alerts.length;
        await blockedWatcher.tick();
        expect(alerts).toHaveLength(n);
        expect(blockedWatcher.status.alerts).toBe(0);
        const row = rows().at(-1)!.split(',');
        expect([row[4], row[37]]).toEqual(['0', reason]);

        clock = at('15:06') + 2000;
        quote.mockResolvedValueOnce({ ...base, price: detectRebound(upTo(at('15:05'))).snap.vwap });
        await blockedWatcher.tick();
        expect(alerts).toHaveLength(n + 1);
        expect(blockedWatcher.status.alerts).toBe(1);
        clock = at('14:56') + 2000;
      }
    } finally {
      quote.mockRestore();
      alerts.length = 0;
    }
  });

  it('allows below-VWAP and unavailable quotes when alert.requireAboveVwap is off', async () => {
    expect(REBOUND_DEFAULTS.alert.requireAboveVwap).toBe(true);
    expect(mergeConfig({}).alert.requireAboveVwap).toBe(true);
    mkdirSync(join(userData, 'watchlist'), { recursive: true });
    writeFileSync(join(userData, 'watchlist', 'watchlist.json'), JSON.stringify({ groups: [{ id: 'g1', name: 'TEST', codes: ['448900'] }], imported: {} }));
    writeFileSync(configPath(), JSON.stringify(mergeConfig({ ...REBOUND_DEFAULTS, poll: { ...REBOUND_DEFAULTS.poll, gapMs: 0, backoffMs: 1, tabReloadSec: 0 }, lowerHigh: { ...REBOUND_DEFAULTS.lowerHigh, block: false }, alert: { ...REBOUND_DEFAULTS.alert, requireAboveVwap: false } })));
    clock = at('14:56') + 2000;
    const vwap = detectRebound(upTo(at('14:55'))).snap.vwap;
    const quote = vi.spyOn(backend, 'quote');
    const base = await backend.quote('448900');
    try {
      for (const mode of ['below_vwap', 'quote_unavailable'] as const) {
        if (mode === 'below_vwap') quote.mockResolvedValueOnce({ ...base, price: vwap - 1 });
        else quote.mockRejectedValueOnce(new Error('quote failed'));
        const w = mkWatcher();
        const n = alerts.length;
        await w.tick();
        expect(alerts).toHaveLength(n + 1);
        expect(w.status.alerts).toBe(1);
        const row = rows().at(-1)!.split(',');
        expect([row[4], row[37]]).toEqual(['1', '']);
      }
    } finally {
      quote.mockRestore();
      alerts.length = 0;
    }
  });

  it('14:55 under lower highs, no divergence exemption: logged only; 15:05 with the exemption: alerted (no cooldown from 14:55)', async () => {
    mkdirSync(join(userData, 'watchlist'), { recursive: true });
    writeFileSync(join(userData, 'watchlist', 'watchlist.json'), JSON.stringify({ groups: [{ id: 'g1', name: 'TEST', codes: ['448900'] }], imported: {} }));
    setLh({ block: true, divExempt: false });
    const n0 = rows().length;
    await watcher.tick();
    expect(alerts).toHaveLength(0);
    const r = rows();
    expect(r).toHaveLength(n0 + 1);
    const f = r[r.length - 1].split(',');
    expect([f[1], f[4], f[30], f[37]]).toEqual(['14:55', '0', 'lh', 'lower_high']);
    setLh({ block: true, divExempt: true });
    clock = at('15:06') + 2000;
    await watcher.tick();
    expect(alerts.map((a) => hm(a.res.snap.t))).toEqual(['15:05']);
    expect(alerts[0].res.lowerHigh).toMatchObject({ state: 'lh', div: true, blocked: false });
    expect(rows().at(-1)!.split(',')[4]).toBe('1');
  });

  it('(Codex) not judged (no swing highs in range) with block on: alerted as usual', async () => {
    mkdirSync(join(userData, 'watchlist'), { recursive: true }); // runs on its own too
    writeFileSync(join(userData, 'watchlist', 'watchlist.json'), JSON.stringify({ groups: [{ id: 'g1', name: 'TEST', codes: ['448900'] }], imported: {} }));
    const w = mkWatcher();
    alerts.length = 0;
    clock = at('14:56') + 2000;
    setLh({ block: true, divExempt: false, rangeBars: 1 });
    await w.tick();
    expect(alerts.map((a) => hm(a.res.snap.t))).toEqual(['14:55']);
    expect(alerts[0].res.lowerHigh).toMatchObject({ state: 'na', blocked: false });
    const f = rows().at(-1)!.split(',');
    expect([f[1], f[4], f[30], f[37]]).toEqual(['14:55', '1', 'na', '']);
  });
});

// [2026-12-14] (Codex 66) lowerLow.block in the live watcher - the same contract as lowerHigh.block above
describe('watcher pass - lower lows blocked', () => {
  const ll = parseBars(readFileSync(join(__dirname, 'rebound_465480_20261211.csv'), 'utf8'));
  let clock = at('12:32', '20261211') + 2000;
  const alerts: AlertInfo[] = [];
  const backend = {
    kind: 'kis',
    chart: async () => ({ bars: ll.filter((b) => b.t <= clock), name: '인스피언' }),
    quote: async () => ({ code: '465480', price: 7000, change: 0, changePct: 0, sign: '3' }), // above VWAP: the VWAP gate passes
  } as unknown as MarketBackend;
  const watcher = new ReboundWatcher({ backend: () => backend, master: { get: () => undefined, nxtKnown: false }, log: () => undefined, alert: (a) => alerts.push(a), status: () => undefined, now: () => clock });
  let stamp = Math.floor(Date.now() / 1000) + 20000;
  const setLl = (block: boolean) => {
    const cfg = mergeConfig({ ...REBOUND_DEFAULTS, poll: { ...REBOUND_DEFAULTS.poll, gapMs: 0, backoffMs: 1, tabReloadSec: 0 }, lowerLow: { block } });
    mkdirSync(join(userData, 'rebound'), { recursive: true });
    writeFileSync(configPath(), JSON.stringify(cfg));
    stamp += 10;
    utimesSync(configPath(), stamp, stamp);
  };
  const rows = () => {
    const f = join(userData, 'rebound', 'detections_20261211.csv');
    return existsSync(f) ? readFileSync(f, 'utf8').trim().split('\r\n').slice(1) : [];
  };

  it('12:31 under lower lows: logged only (alerted 0, lower_low); 12:32 with the block off: alerted (no cooldown from 12:31)', async () => {
    mkdirSync(join(userData, 'watchlist'), { recursive: true });
    writeFileSync(join(userData, 'watchlist', 'watchlist.json'), JSON.stringify({ groups: [{ id: 'g1', name: 'TEST', codes: ['465480'] }], imported: {} }));
    setLl(true);
    await watcher.tick();
    expect(alerts).toHaveLength(0);
    const r = rows();
    expect(r).toHaveLength(1);
    const f = r[0].split(',');
    expect([f[1], f[4], f[37], f[41], f[46]]).toEqual(['12:31', '0', 'lower_low', 'll', '6110']);
    setLl(false);
    clock = at('12:33', '20261211') + 2000;
    await watcher.tick();
    expect(alerts.map((a) => hm(a.res.snap.t))).toEqual(['12:32']);
    expect(alerts[0].res.lowerLow).toMatchObject({ state: 'll', blocked: false });
    expect(rows().at(-1)!.split(',')[4]).toBe('1');
  });
});
