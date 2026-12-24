/*
 * Update log
 * - [2026-12-24] type=test - parallel back-fill (ticksParallel): whole day by cursor = every trade once, newest first, several calls
 *   in flight, a later failure keeps the unbroken part, a first failure throws, catch-up (`until`) stays serial; (agy 1) the same
 *   trades as the serial loop, a retry after a failed first call, resuming to the end after a later failure, a long stretch without
 *   trades after the close skipped without a call per range; (agy 2) a busy range right after a gap: the gap costs about one call
 *   per worker
 * - [2026-11-06] type=test - tick back-fill: inquire_time_itemconclusion rows -> trades (side from ask / bid), KisMarket.ticks() paging
 *   (boundary overlap removed by accumulated volume, a second with more than 30 trades stepped over, `until` stop, UN only on the real
 *   server), acml-based merge / realtime replace / ordering
 * - [2026-11-06] type=test - review fixes: realtime batch merged in one pass and a REST copy found beyond 500 trades; demo ticks keep
 *   their identity across calls and honour cursor / until
 */

import { describe, expect, it, vi } from 'vitest';

vi.mock('electron', () => ({ app: { getPath: () => '.' }, safeStorage: {} }));

import { toConclusionTrades, type TradeTick } from '../src/shared/kis';
import { acmlMismatches, addRealtimeTrade, addRealtimeTrades, mergeTrades } from '../src/shared/live';
import { DemoMarket } from '../src/main/demoMarket';
import { KisMarket } from '../src/main/kisMarket';

const row = (time: string, price: number, vol: number, acml: number) => ({
  stck_cntg_hour: time,
  stck_prpr: String(price),
  prdy_vrss: '-100',
  prdy_vrss_sign: '5',
  askp: '1001',
  bidp: '1000',
  tday_rltv: '100.00',
  cnqn: String(vol),
  acml_vol: String(acml),
});

describe('toConclusionTrades', () => {
  it('parses volume / acml and infers the side from the quote', () => {
    const t = toConclusionTrades([row('100001', 1001, 5, 500), row('100000', 1000, 3, 495), { ...row('100000', 1000, 1, 0) }]);
    expect(t).toHaveLength(2); // a row without acml is dropped
    expect(t[0]).toMatchObject({ time: '100001', price: 1001, volume: 5, acml: 500, side: 1 });
    expect(t[1].side).toBe(5);
  });
});

/** fake KIS: today's trades (newest first), answers "trades at or before hour", 30 per call */
function fakeMarket(all: ReturnType<typeof row>[], env: 'real' | 'paper' = 'real', nxt = true) {
  const calls: Record<string, string>[] = [];
  const client = {
    env,
    get: async (api: string, p: Record<string, string>) => {
      if (api === 'search_stock_info') return { output: { cptt_trad_tr_psbl_yn: nxt ? 'Y' : 'N', nxt_tr_stop_yn: 'N' } };
      calls.push(p);
      return { output2: all.filter((o) => o.stck_cntg_hour <= p.FID_INPUT_HOUR_1).slice(0, 30) };
    },
  };
  return { m: new KisMarket(client as never), calls };
}

/** n trades, `perSec` per second, newest first, ending at 10:00:59 */
function day(n: number, perSec: number) {
  const out: ReturnType<typeof row>[] = [];
  let acml = 100000;
  for (let i = 0; i < n; i++) {
    const sec = 10 * 3600 + 59 - Math.floor(i / perSec);
    const h = [Math.floor(sec / 3600), Math.floor(sec / 60) % 60, sec % 60].map((v) => String(v).padStart(2, '0')).join('');
    out.push(row(h, 1000, 1, acml));
    acml -= 1;
  }
  return out;
}

describe('KisMarket.ticks', () => {
  it('pages backwards without duplicates and reports the cursor', async () => {
    const { m, calls } = fakeMarket(day(200, 4));
    const r = await m.ticks({ code: '000660', cursor: { hour: '100059', acml: Infinity }, pages: 20 });
    const acmls = r.trades.map((t) => t.acml);
    expect(new Set(acmls).size).toBe(acmls.length);
    expect(r.trades).toHaveLength(200);
    expect(r.skipped).toBe(0);
    expect(r.next).toBeNull(); // last page was short: start of the day
    expect(calls[0].FID_COND_MRKT_DIV_CODE).toBe('UN');
  });
  it('steps over a second with more than 30 trades', async () => {
    const { m } = fakeMarket(day(120, 40));
    const r = await m.ticks({ code: '000660', cursor: { hour: '100059', acml: Infinity }, pages: 20 });
    expect(r.skipped).toBeGreaterThan(0);
    expect(new Set(r.trades.map((t) => t.acml)).size).toBe(r.trades.length);
  });
  it('stops at `until` and uses J on the paper server', async () => {
    const { m, calls } = fakeMarket(day(300, 2), 'paper');
    const r = await m.ticks({ code: '000660', cursor: { hour: '100059', acml: Infinity }, pages: 20, until: 99950 });
    expect(calls.length).toBeLessThan(5);
    expect(r.trades.some((t) => (t.acml as number) <= 99950)).toBe(true);
    expect(calls[0].FID_COND_MRKT_DIV_CODE).toBe('J');
  });
});

describe('acml merge', () => {
  const t = (time: string, acml: number, price = 100): TradeTick => ({ time, price, volume: 1, change: 0, side: 0, acml });
  it('dedupes and orders by (time, acml)', () => {
    const out = mergeTrades([t('100001', 10), t('100000', 8)], [t('100001', 11), t('100001', 10), t('100000', 9), t('099959', 7)]);
    expect(out.map((x) => x.acml)).toEqual([11, 10, 9, 8, 7]);
  });
  it('a realtime trade replaces its REST copy, a new one goes in order', () => {
    const seeded = mergeTrades([], [t('100001', 11), t('100000', 9)]);
    const same = addRealtimeTrade(seeded, { ...t('100001', 11), side: 1 });
    expect(same).toHaveLength(2);
    expect(same[0]).toMatchObject({ acml: 11, side: 1 });
    expect(addRealtimeTrade(seeded, t('100000', 10)).map((x) => x.acml)).toEqual([11, 10, 9]);
    expect(addRealtimeTrade(seeded, t('100002', 12))[0].acml).toBe(12);
  });
});

describe('review fixes', () => {
  const t = (time: string, acml: number): TradeTick => ({ time, price: 100, volume: 1, change: 0, side: 0, acml });
  it('replaces a REST copy far down the cache and adds a batch in order', () => {
    const list = Array.from({ length: 1000 }, (_, i) => ({ ...t('100000', 5000 - i), rest: true }));
    const out = addRealtimeTrades(list, [{ ...t('100000', 4300), side: 1 }, t('100001', 6000), t('100001', 6001)]);
    expect(out).toHaveLength(1002);
    expect(out.filter((x) => x.acml === 4300)).toHaveLength(1);
    expect(out.find((x) => x.acml === 4300)?.side).toBe(1);
    expect(out.slice(0, 3).map((x) => x.acml)).toEqual([6001, 6000, 5000]);
    expect(addRealtimeTrade(list, t('100000', 4300))).toHaveLength(1000);
  });
  it('demo ticks: same identity across calls, cursor continues, until stops', async () => {
    const d = new DemoMarket();
    const a = await d.ticks({ code: '005930', pages: 2 });
    const b = await d.ticks({ code: '005930', pages: 1 });
    if (!a.trades.length) return; // before 09:00 there is nothing to page
    // a second may pass between the calls: compare the trades both calls returned
    const byA = new Map(a.trades.map((x) => [x.acml, x.price]));
    const common = b.trades.filter((x) => byA.has(x.acml));
    expect(common.length).toBeGreaterThan(20);
    for (const x of common) expect(x.price).toBe(byA.get(x.acml));
    if (a.next) {
      const c = await d.ticks({ code: '005930', cursor: a.next, pages: 1 });
      expect(Math.max(...c.trades.map((x) => x.acml as number))).toBeLessThan(Math.min(...a.trades.map((x) => x.acml as number)));
    }
    const u = await d.ticks({ code: '005930', pages: 20, until: a.trades[5].acml });
    expect(u.trades.every((x) => (x.acml as number) > (a.trades[5].acml as number))).toBe(true);
    expect(u.trades.length).toBeLessThan(10);
  });
});

describe('acmlMismatches', () => {
  const t = (acml: number, rest?: boolean): TradeTick => ({ time: '100000', price: 100, volume: 5, change: 0, side: 0, acml, rest });
  it('flags the same trade shape with different REST / realtime acml only', () => {
    expect(acmlMismatches([t(10), t(10, true)])).toBe(0); // matched (would be one trade in practice)
    expect(acmlMismatches([t(500), t(10, true)])).toBe(1); // different bases
    expect(acmlMismatches([t(10, true), t(20, true)])).toBe(0); // REST only
  });
});

/** [2026-12-24] a day with a busy opening (several trades a second), quiet midday, a burst second; newest first */
function realDay() {
  const asc: ReturnType<typeof row>[] = [];
  let acml = 1000;
  const h = (sec: number) => [Math.floor(sec / 3600), Math.floor(sec / 60) % 60, sec % 60].map((v) => String(v).padStart(2, '0')).join('');
  for (let sec = 9 * 3600; sec < 9 * 3600 + 3 * 3600; sec++) {
    const k = sec < 9 * 3600 + 600 ? 3 : sec === 9 * 3600 + 1800 ? 45 : sec % 7 === 0 ? 1 : 0;
    for (let i = 0; i < k; i++) asc.push(row(h(sec), 1000 + (sec % 50), 1, (acml += 1 + (i % 3))));
  }
  return asc.reverse();
}

function slowMarket(all: ReturnType<typeof row>[], failAt = -1) {
  let inflight = 0;
  let maxInflight = 0;
  let n = 0;
  const client = {
    env: 'real',
    get: async (api: string, p: Record<string, string>) => {
      if (api === 'search_stock_info') return { output: { cptt_trad_tr_psbl_yn: 'N', nxt_tr_stop_yn: 'N' } };
      const me = n++;
      inflight++;
      maxInflight = Math.max(maxInflight, inflight);
      await new Promise((r) => setImmediate(r));
      inflight--;
      if (me === failAt) throw new Error('boom');
      return { output2: all.filter((o) => o.stck_cntg_hour <= p.FID_INPUT_HOUR_1).slice(0, 30) };
    },
  };
  return { m: new KisMarket(client as never), stats: () => ({ maxInflight, calls: n }) };
}

describe('KisMarket.ticks parallel back-fill', () => {
  it('the whole day by cursor: every reachable trade once, newest first, several calls in flight', async () => {
    const all = realDay();
    const { m, stats } = slowMarket(all);
    const got: TradeTick[] = [];
    let cursor: Parameters<KisMarket['ticks']>[0]['cursor'] = { hour: '115959', acml: Infinity };
    let skipped = 0;
    for (let i = 0; i < 200 && cursor; i++) {
      const r = await m.ticks({ code: '000660', cursor, pages: 20 });
      got.push(...r.trades);
      skipped += r.skipped;
      cursor = r.next ?? undefined;
      if (!r.next) break;
    }
    expect(cursor).toBeUndefined(); // reached the start of the day
    const acmls = got.map((t) => t.acml as number);
    expect(new Set(acmls).size).toBe(acmls.length); // no duplicates
    for (let i = 1; i < acmls.length; i++) expect(acmls[i]).toBeLessThan(acmls[i - 1]); // newest first, unbroken order
    // everything except the burst second beyond its first 30 (KIS cannot page inside one second)
    const burst = all.filter((o) => o.stck_cntg_hour === '093000').length;
    expect(got.length).toBeGreaterThanOrEqual(all.length - (burst - 30));
    expect(got.length).toBeLessThanOrEqual(all.length);
    expect(skipped).toBeGreaterThan(0);
    expect(stats().maxInflight).toBeGreaterThan(1);
    expect(stats().maxInflight).toBeLessThanOrEqual(4);
    // the serial loop would need about one call per 30 trades; ranges cost a little overlap only
    expect(stats().calls).toBeLessThan((all.length / 30) * 1.3 + 20); // ranges kept between calls are not asked again
  });
  it('a later failure keeps the unbroken part and a cursor; a first failure throws', async () => {
    const all = realDay();
    const a = slowMarket(all, 3);
    const r = await a.m.ticks({ code: '000660', cursor: { hour: '115959', acml: Infinity }, pages: 20 });
    expect(r.trades.length).toBeGreaterThan(0);
    expect(r.next).not.toBeNull();
    const b = slowMarket(all, 0);
    await expect(b.m.ticks({ code: '000660', cursor: { hour: '115959', acml: Infinity }, pages: 20 })).rejects.toThrow('boom');
  });
  it('the catch-up (`until`) stays one call at a time', async () => {
    const { m, stats } = slowMarket(realDay());
    await m.ticks({ code: '000660', cursor: { hour: '115959', acml: Infinity }, pages: 10, until: 1 });
    expect(stats().maxInflight).toBe(1);
  });
});

/** [2026-12-24] (agy 1) busy 09:00-09:10 with a 45-trade second, nothing until 11:00, quiet 11:00-11:30; newest first */
function gapDay() {
  const asc: ReturnType<typeof row>[] = [];
  let acml = 1000;
  const h = (sec: number) => [Math.floor(sec / 3600), Math.floor(sec / 60) % 60, sec % 60].map((v) => String(v).padStart(2, '0')).join('');
  for (let sec = 9 * 3600; sec < 11.5 * 3600; sec++) {
    const k = sec < 9 * 3600 + 600 ? (sec === 9 * 3600 + 300 ? 45 : 3) : sec >= 11 * 3600 && sec % 7 === 0 ? 1 : 0;
    for (let i = 0; i < k; i++) asc.push(row(h(sec), 1000 + (sec % 50), 1, (acml += 1 + (i % 3))));
  }
  return asc.reverse();
}

/** follow the cursor to the start of the day; retry a failed call once */
async function wholeDay(m: KisMarket, hour: string, pages: number) {
  const got: TradeTick[] = [];
  let cursor: Parameters<KisMarket['ticks']>[0]['cursor'] = { hour, acml: Infinity };
  let skipped = 0;
  let fails = 0;
  for (let i = 0; i < 2000 && cursor; i++) {
    let r: Awaited<ReturnType<KisMarket['ticks']>>;
    try {
      r = await m.ticks({ code: '000660', cursor, pages });
    } catch {
      fails++;
      continue;
    }
    got.push(...r.trades);
    skipped += r.skipped;
    cursor = r.next ?? undefined;
  }
  return { acmls: got.map((t) => t.acml as number), skipped, fails, left: cursor };
}

describe('KisMarket.ticks parallel back-fill (agy 1)', () => {
  for (const [name, mk, hour] of [['busy day', realDay, '115959'], ['gap + after the close', gapDay, '160000']] as const) {
    it(`${name}: the same trades as the serial loop, calls bounded`, async () => {
      const all = mk();
      const serial = await wholeDay(slowMarket(all).m, hour, 2);
      const p = slowMarket(all);
      const par = await wholeDay(p.m, hour, 20);
      expect(par.left).toBeUndefined();
      expect(serial.left).toBeUndefined();
      expect(par.acmls).toEqual(serial.acmls);
      expect(par.skipped).toBe(serial.skipped);
      expect(p.stats().calls).toBeLessThan((all.length / 30) * 1.3 + 20);
    });
  }
  it('a failed first call keeps nothing: the retry gives the same answer as a fresh call', async () => {
    const all = gapDay();
    const a = slowMarket(all, 0);
    await expect(a.m.ticks({ code: '000660', cursor: { hour: '160000', acml: Infinity }, pages: 20 })).rejects.toThrow('boom');
    const retry = await a.m.ticks({ code: '000660', cursor: { hour: '160000', acml: Infinity }, pages: 20 });
    const fresh = await slowMarket(all).m.ticks({ code: '000660', cursor: { hour: '160000', acml: Infinity }, pages: 20 });
    expect(retry.trades.map((t) => t.acml)).toEqual(fresh.trades.map((t) => t.acml));
    expect(retry.next).toEqual(fresh.next);
    expect(retry.skipped).toBe(fresh.skipped);
  });
  it('a later failure: following the cursor to the start still gives every trade once', async () => {
    for (const failAt of [3, 7, 12]) {
      const all = realDay();
      const serial = await wholeDay(slowMarket(all).m, '115959', 2);
      const par = await wholeDay(slowMarket(all, failAt).m, '115959', 20);
      expect(par.left).toBeUndefined();
      expect(par.acmls).toEqual(serial.acmls);
    }
  });
});

describe('KisMarket.ticks parallel back-fill (agy 2)', () => {
  it('a gap before a range of many pages costs about one call per worker, not one per range', async () => {
    const asc: ReturnType<typeof row>[] = [];
    let acml = 1000;
    const h = (sec: number) => [Math.floor(sec / 3600), Math.floor(sec / 60) % 60, sec % 60].map((v) => String(v).padStart(2, '0')).join('');
    for (let sec = 9 * 3600; sec < 11.5 * 3600; sec++) {
      const busy = sec < 9 * 3600 + 600 || (sec >= 11 * 3600 && sec < 11 * 3600 + 600);
      const k = busy ? 3 : sec >= 11 * 3600 + 600 && sec % 7 === 0 ? 1 : 0;
      for (let i = 0; i < k; i++) asc.push(row(h(sec), 1000, 1, (acml += 1)));
    }
    const all = asc.reverse();
    const s = slowMarket(all);
    const serial = await wholeDay(s.m, '160000', 2);
    for (const w of [undefined, 12]) {
      const p = slowMarket(all);
      const got: number[] = [];
      let cursor: Parameters<KisMarket['ticks']>[0]['cursor'] = { hour: '160000', acml: Infinity, w };
      while (cursor) {
        const r = await p.m.ticks({ code: '000660', cursor, pages: 20 });
        got.push(...r.trades.map((t) => t.acml as number));
        cursor = r.next ?? undefined;
      }
      expect(got).toEqual(serial.acmls);
      // the serial loop's calls plus a few (range overlap, at most one call per worker at each gap); before the agy 2 fix a gap
      // entered with workers running was crawled range by range (+12 / +32 calls here, now +5 / +6)
      expect(p.stats().calls).toBeLessThanOrEqual(s.stats().calls + 10);
    }
  });
});
