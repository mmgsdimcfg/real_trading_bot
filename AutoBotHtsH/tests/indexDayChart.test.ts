/*
 * Update log
 * - [2026-12-15] type=test - (user 2026-12-15: the index window's daily chart stopped at 11-20) index day charts page back by 50-row
 *   pages; (Codex 75) an old 50-bar index cache is reloaded whole once, a normal refresh is one call, week bars grouped from daily
 *   rows stay weekly after a refresh, a failed refresh keeps the cached chart; every chart call of the index window asks for a refresh;
 *   (Codex 76) daily rows starting Fri -> Mon are still grouped, a one-period page reloads the whole history, the cached answer is marked;
 *   (Codex 77) an empty KIS answer beside a cache is a failed refresh (cached answer, the cache kept); (Codex 78) real period bars
 *   whose running bar moves its date (20261214 -> 20261215) replace the cached bar of that period
 */
import { readFileSync } from 'fs';
import { afterEach, describe, expect, it, vi } from 'vitest';

vi.mock('electron', () => ({ app: { getPath: () => '.' }, safeStorage: {} }));

import { KisMarket } from '../src/main/kisMarket';
import type { ChartStore } from '../src/main/chartCache';
import { idxChartReq } from '../src/renderer/src/windows/ListWindows';

afterEach(() => vi.useRealTimers());

class MemStore implements ChartStore {
  m = new Map<string, string>();
  get<T>(k: string) {
    const v = this.m.get(k);
    return v === undefined ? undefined : (JSON.parse(v) as T);
  }
  put<T>(k: string, v: T) {
    this.m.set(k, JSON.stringify(v));
  }
  flush() {}
}

function weekdays(from: string, to: string): string[] {
  const out: string[] = [];
  for (let d = new Date(`${from.slice(0, 4)}-${from.slice(4, 6)}-${from.slice(6)}T00:00:00Z`); ; d = new Date(d.getTime() + 86400000)) {
    const s = d.toISOString().slice(0, 10).replace(/-/g, '');
    if (s > to) break;
    if (d.getUTCDay() !== 0 && d.getUTCDay() !== 6) out.push(s);
  }
  return out;
}

/** fake KIS index server: inquire_daily_indexchartprice answers the newest 50 DAILY rows up to FID_INPUT_DATE_2 (as the real one for
 *  D; for W it stands for a server that answers daily rows) */
function server(days: string[], close: (d: string) => number = () => 5000, rowsPerCall = 50) {
  const calls: Record<string, string>[] = [];
  let fail = false;
  let empty = false;
  const client = {
    env: 'real',
    get: async (api: string, params: Record<string, string>) => {
      if (api !== 'inquire_daily_indexchartprice') return { output: [] };
      calls.push(params);
      if (fail) throw new Error('KIS down');
      if (empty) return { output1: {}, output2: [] };
      const rows = days
        .filter((d) => d <= params.FID_INPUT_DATE_2)
        .reverse()
        .slice(0, rowsPerCall)
        .map((d) => ({ stck_bsop_date: d, bstp_nmix_prpr: String(close(d)), bstp_nmix_oprc: '1', bstp_nmix_hgpr: String(close(d) + 1), bstp_nmix_lwpr: '1', acml_vol: '5' }));
      return { output1: { hts_kor_isnm: '종합' }, output2: rows };
    },
  };
  return { calls, client, down: () => (fail = true), blank: () => (empty = true) };
}
const dayOf = (t: number) => new Date(t + 9 * 3600000).toISOString().slice(0, 10).replace(/-/g, '');
const at = (iso: string) => vi.setSystemTime(new Date(`${iso}+09:00`));
const REQ = idxChartReq({ code: '0001', kind: 'day' as const, n: 1, index: true });

describe('[2026-12-15] index day chart', () => {
  it('pages back by 50-row pages (5 pages = 250 bars, enough for MA200)', async () => {
    vi.useFakeTimers();
    at('2026-12-15T14:00:00');
    const s = server(weekdays('20250101', '20261215'));
    const r = await new KisMarket(s.client as never, () => false, new MemStore()).chart({ code: '0001', kind: 'day', n: 1, index: true });
    expect(s.calls).toHaveLength(5);
    expect(r.bars).toHaveLength(250);
    expect(dayOf(r.bars[r.bars.length - 1].t)).toBe('20261215');
  });

  it('(Codex 75) the real old copy: 50 bars to 11-20 without hv, same closes -> reloaded whole once, then one call a refresh', async () => {
    vi.useFakeTimers();
    at('2026-11-20T09:00:00');
    const disk = new MemStore();
    // the 11-20 copy as the old app kept it: 50 bars, no history version
    const early = server(weekdays('20250101', '20261120'));
    await new KisMarket(early.client as never, () => false, disk).chart({ code: '0001', kind: 'day', n: 1, index: true });
    const k = 'real_0001|D|i';
    const old = disk.get<{ bars: unknown[]; hv?: number }>(k)!;
    disk.put(k, { ...old, bars: old.bars.slice(-50), hv: undefined });
    at('2026-12-15T14:00:00');
    const s = server(weekdays('20250101', '20261215'));
    const m = new KisMarket(s.client as never, () => false, disk);
    // without refresh (the old index window): the copy, stale
    const stale = await m.chart({ code: '0001', kind: 'day', n: 1, index: true });
    expect(s.calls).toHaveLength(0);
    expect(stale.stale).toBe(true);
    expect(dayOf(stale.bars[stale.bars.length - 1].t)).toBe('20261120');
    // the index window's call: the whole history again (the closes fit, but the copy is from before the 50-row paging)
    const r = await m.chart(REQ);
    expect(dayOf(r.bars[r.bars.length - 1].t)).toBe('20261215');
    expect(r.bars.length).toBeGreaterThanOrEqual(200);
    const n = s.calls.length;
    // the next poll: the newest page only
    const r2 = await m.chart(REQ);
    expect(s.calls.length - n).toBe(1);
    expect(r2.bars).toHaveLength(r.bars.length);
  });

  it('(Codex 75) week bars grouped from daily rows stay weekly after a refresh', async () => {
    vi.useFakeTimers();
    at('2026-12-01T14:00:00');
    const disk = new MemStore();
    const wk = { code: '0001', kind: 'week' as const, n: 1, index: true };
    const s = server(weekdays('20250101', '20261215'));
    const m = new KisMarket(s.client as never, () => false, disk);
    const first = await m.chart(wk);
    at('2026-12-15T14:00:00');
    const r = await m.chart(idxChartReq(wk));
    expect(r.bars.length).toBeGreaterThanOrEqual(first.bars.length);
    for (let i = 1; i < r.bars.length; i++) expect(r.bars[i].t - r.bars[i - 1].t).toBeGreaterThanOrEqual(3 * 86400000);
    expect(dayOf(r.bars[r.bars.length - 1].t) >= '20261214').toBe(true);
  });

  it('(Codex 75) a failed refresh keeps the cached chart with a note (no stale flag - no instant re-ask loop)', async () => {
    vi.useFakeTimers();
    at('2026-12-15T10:00:00');
    const s = server(weekdays('20250101', '20261215'));
    const m = new KisMarket(s.client as never, () => false, new MemStore());
    const r1 = await m.chart(REQ);
    s.down();
    at('2026-12-15T10:05:00');
    const r2 = await m.chart(REQ);
    expect(r2.bars).toHaveLength(r1.bars.length);
    expect(r2.note).toMatch(/저장된 차트/);
    expect(r2.cached).toBe(true);
    expect(r2.stale).toBeUndefined();
    // no cache at all: the error as before
    await expect(new KisMarket(s.client as never, () => false, new MemStore()).chart(REQ)).rejects.toThrow('KIS down');
  });

  it('idxChartReq adds refresh; every chart call of the index window goes through it', () => {
    expect(idxChartReq({ code: '0001', kind: 'day', n: 1, index: true })).toEqual({ code: '0001', kind: 'day', n: 1, index: true, refresh: true });
    const src = readFileSync('src/renderer/src/windows/ListWindows.tsx', 'utf8');
    const calls = src.split(/\r?\n/).filter((l) => l.includes("useCall<ChartRes>('chart'"));
    expect(calls.length).toBeGreaterThanOrEqual(5);
    for (const c of calls) expect(c).toMatch(/useCall<ChartRes>\('chart', \[(idxChartReq\(|idxReqOf\(|req\])/);
    expect(src).toMatch(/const req = idxChartReq\(/);
    expect(src).toMatch(/function idxReqOf[\s\S]{0,400}?return idxChartReq\([\s\S]{0,200}?return idxChartReq\(/);
  });

  it('(Codex 76) daily rows whose oldest two days are Fri -> Mon (3 days apart) are still grouped into weeks', async () => {
    vi.useFakeTimers();
    at('2026-12-15T14:00:00');
    // one page of daily rows from a Friday: the old first-gap check (Fri -> Mon = 3 days) took them for week bars
    const days = weekdays('20260904', '20261215'); // 2026-09-04 = Friday
    const s = server(days, () => 5000, 200);
    const r = await new KisMarket(s.client as never, () => false, new MemStore()).chart({ code: '0001', kind: 'week', n: 1, index: true });
    expect(dayOf(r.bars[0].t)).toBe('20260904');
    for (let i = 1; i < r.bars.length; i++) expect(r.bars[i].t - r.bars[i - 1].t).toBeGreaterThanOrEqual(3 * 86400000);
    expect(r.bars.length).toBeLessThan(20);
  });

  it('(Codex 76) a year page of daily rows (one group) reloads the whole history - the newest close is updated', async () => {
    vi.useFakeTimers();
    at('2026-12-10T14:00:00');
    let px = 5000;
    const s = server(weekdays('20261001', '20261215'), () => px);
    const m = new KisMarket(s.client as never, () => false, new MemStore());
    const yr = { code: '0001', kind: 'year' as const, n: 1, index: true };
    const first = await m.chart(yr);
    expect(first.bars).toHaveLength(1);
    expect(first.bars[0].c).toBe(5000);
    px = 5100;
    at('2026-12-15T14:00:00');
    const r = await m.chart(idxChartReq(yr));
    expect(r.bars).toHaveLength(1);
    expect(r.bars[0].c).toBe(5100);
  });

  it('(Codex 77) an empty KIS answer beside a cache: the cached answer, the cache (bars and time) kept', async () => {
    vi.useFakeTimers();
    at('2026-12-15T10:00:00');
    const disk = new MemStore();
    const s = server(weekdays('20250101', '20261215'));
    const m = new KisMarket(s.client as never, () => false, disk);
    const r1 = await m.chart(REQ);
    const saved = disk.get<{ at: number; bars: unknown[] }>('real_0001|D|i')!;
    s.blank();
    at('2026-12-15T10:05:00');
    const r2 = await m.chart(REQ);
    expect(r2.cached).toBe(true);
    expect(r2.bars).toHaveLength(r1.bars.length);
    const kept = disk.get<{ at: number; bars: unknown[] }>('real_0001|D|i')!;
    expect(kept.at).toBe(saved.at);
    expect(kept.bars).toHaveLength(saved.bars.length);
    // an old index copy (whole reload) that gets nothing: the cache is not replaced by nothing either
    disk.put('real_0001|D|i', { ...saved, hv: undefined });
    const m2 = new KisMarket(s.client as never, () => false, disk);
    const r3 = await m2.chart(REQ);
    expect(r3.cached).toBe(true);
    expect(disk.get<{ bars: unknown[] }>('real_0001|D|i')!.bars).toHaveLength(saved.bars.length);
  });

  it('(Codex 78) real year / week bars: the running bar moves its date and replaces the cached one of the same period', async () => {
    vi.useFakeTimers();
    // KIS period bars as answered live: past periods dated by their last trading day, the running one by today
    let rows: Record<string, string[]> = { Y: ['20241230', '20251230', '20261214'], W: ['20261127', '20261204', '20261211', '20261214'] };
    let px = 5000;
    let calls = 0;
    const client = {
      env: 'real',
      get: async (_api: string, params: Record<string, string>) => (calls++, {
        output1: { hts_kor_isnm: '종합' },
        output2: [...rows[params.FID_PERIOD_DIV_CODE]].reverse().map((d, i) => {
          const c = i === 0 ? px : 5000; // only the running (newest) bar moves: the refresh takes the merge path, not a reload
          return { stck_bsop_date: d, bstp_nmix_prpr: String(c), bstp_nmix_oprc: '1', bstp_nmix_hgpr: String(c + 1), bstp_nmix_lwpr: '1', acml_vol: '5' };
        }),
      }),
    };
    calls = 0;
    at('2026-12-14T15:00:00');
    const m = new KisMarket(client as never, () => false, new MemStore());
    const yr = { code: '0001', kind: 'year' as const, n: 1, index: true };
    const wk = { code: '0001', kind: 'week' as const, n: 1, index: true };
    await m.chart(yr);
    await m.chart(wk);
    at('2026-12-15T15:00:00');
    rows = { Y: ['20241230', '20251230', '20261215'], W: ['20261127', '20261204', '20261211', '20261215'] };
    px = 5100;
    calls = 0;
    const y = await m.chart(idxChartReq(yr));
    expect(calls).toBe(1); // the newest page merged (no whole reload)
    expect(y.bars.map((b) => dayOf(b.t))).toEqual(['20241230', '20251230', '20261215']);
    expect(y.bars[2].c).toBe(5100);
    calls = 0;
    const w = await m.chart(idxChartReq(wk));
    expect(calls).toBe(1);
    expect(w.bars.map((b) => dayOf(b.t))).toEqual(['20261127', '20261204', '20261211', '20261215']);
    expect(w.bars[3].c).toBe(5100);
  });
});
