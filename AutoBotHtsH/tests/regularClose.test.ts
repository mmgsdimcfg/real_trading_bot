/*
 * Update log
 * - [2026-12-23] type=test - (user 2026-12-23: 관심종목 54,100 +5.25% / 일봉 +6.08% / 분봉 53,300 - every window the same, 정규장 종가
 *   기준) KRX symbols outside the regular session: watchlist row, quote and the newest day bar take the J minute chart's 15:30 close;
 *   day charts of KRX symbols load J (an old UN cache is reloaded), day bars carry the official previous close r; KRX minute charts end
 *   at 15:30; NXT symbols and the regular session are left as KIS answers; a weekday holiday counts as closed (chk_holiday)
 */
import { afterEach, describe, expect, it, vi } from 'vitest';

vi.mock('electron', () => ({ app: { getPath: () => '.' }, safeStorage: {} }));

import { KisMarket } from '../src/main/kisMarket';
import type { ChartStore } from '../src/main/chartCache';
import { dailyRowsToBars, regularCloseOf, regularMinutes, withRegularClose } from '../src/shared/kis';

afterEach(() => vi.useRealTimers());
const at = (iso: string) => {
  vi.useFakeTimers({ toFake: ['Date'] });
  vi.setSystemTime(new Date(`${iso}+09:00`));
};
const hm = (t: number) => new Date(t + 9 * 3600000).toISOString().slice(11, 16);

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

/** 073490 on 2026-12-23 as KIS answered it at 21:39: 15:30 close 53,200, J price / day row 54,100 (시간외 단일가), 기준가 51,400 */
const MIN_ROWS = [
  ['152900', '53100', '0'],
  ['153000', '53200', '3275'],
  ['153100', '53200', '0'],
  ['155900', '53200', '0'],
  ['160000', '53300', '10'],
].map(([h, p, v]) => ({ stck_bsop_date: '20261223', stck_cntg_hour: h, stck_prpr: p, stck_oprc: p, stck_hgpr: p, stck_lwpr: p, cntg_vol: v }));
const DAY = (mk: string) =>
  mk === 'UN'
    ? [
        { stck_bsop_date: '20261223', stck_clpr: '54100', stck_oprc: '51500', stck_hgpr: '54100', stck_lwpr: '49850', acml_vol: '258365', prdy_vrss: '2700', prdy_vrss_sign: '2' },
        { stck_bsop_date: '20261222', stck_clpr: '51000', stck_oprc: '52900', stck_hgpr: '53900', stck_lwpr: '49800', acml_vol: '327690', prdy_vrss: '400', prdy_vrss_sign: '5' },
        { stck_bsop_date: '20261221', stck_clpr: '52100', stck_oprc: '48100', stck_hgpr: '54000', stck_lwpr: '48100', acml_vol: '692300', prdy_vrss: '4950', prdy_vrss_sign: '2' },
      ]
    : [
        { stck_bsop_date: '20261223', stck_clpr: '54100', stck_oprc: '51500', stck_hgpr: '54100', stck_lwpr: '49850', acml_vol: '258365', prdy_vrss: '2700', prdy_vrss_sign: '2' },
        { stck_bsop_date: '20261222', stck_clpr: '51400', stck_oprc: '52900', stck_hgpr: '53900', stck_lwpr: '49800', acml_vol: '327690', prdy_vrss: '0', prdy_vrss_sign: '3' },
        { stck_bsop_date: '20261221', stck_clpr: '51400', stck_oprc: '48100', stck_hgpr: '54000', stck_lwpr: '48100', acml_vol: '692300', prdy_vrss: '4250', prdy_vrss_sign: '2' },
      ];

function server(opts: { holiday?: boolean; nxt?: boolean; minRows?: () => typeof MIN_ROWS; minFail?: () => boolean } = {}) {
  const calls: { api: string; p: Record<string, string> }[] = [];
  const client = {
    env: 'real',
    get: async (api: string, p: Record<string, string>) => {
      calls.push({ api, p });
      if (api === 'chk_holiday') return { output: [{ bass_dt: p.BASS_DT, opnd_yn: opts.holiday ? 'N' : 'Y' }] };
      if (api === 'search_stock_info') return { output: { cptt_trad_tr_psbl_yn: opts.nxt ? 'Y' : 'N', nxt_tr_stop_yn: 'N' } };
      if (api === 'inquire_time_itemchartprice') {
        if (opts.minFail?.()) throw new Error('fetch failed');
        const rows = opts.minRows ? opts.minRows() : MIN_ROWS;
        return { output1: { hts_kor_isnm: 'LIG아큐버' }, output2: rows.filter((o) => o.stck_cntg_hour <= p.FID_INPUT_HOUR_1).reverse() };
      }
      if (api === 'inquire_time_dailychartprice') return { output2: [] };
      if (api === 'inquire_daily_itemchartprice') return { output1: { hts_kor_isnm: 'LIG아큐버' }, output2: DAY(p.FID_COND_MRKT_DIV_CODE) };
      if (api === 'inquire_price')
        return { output: { stck_prpr: '54100', prdy_vrss: '2700', prdy_vrss_sign: '2', prdy_ctrt: '5.25', stck_sdpr: '51400', stck_hgpr: '54100' } };
      if (api === 'intstock_multprice')
        return {
          output: [{ inter_shrn_iscd: '073490', inter_kor_isnm: 'LIG아큐버', inter2_prpr: '54100', inter2_prdy_vrss: '2700', prdy_vrss_sign: '2', prdy_ctrt: '5.25', acml_vol: '258365' }],
        };
      return { output: [] };
    },
  };
  return { calls, client, count: (api: string) => calls.filter((c) => c.api === api).length };
}
const market = (s: ReturnType<typeof server>, nxt = false, disk: ChartStore | null = null) =>
  new KisMarket(s.client as never, () => nxt, disk);

describe('[2026-12-23] shared helpers', () => {
  it('regular close = the newest day bar starting by 15:30, not the 16:00 시간외 단일가', () => {
    expect(regularCloseOf(MIN_ROWS)).toEqual({ date: '20261223', close: 53200, auction: true });
    // no closing-auction bar (yet / at all): the last trade before, marked
    expect(regularCloseOf(MIN_ROWS.slice(0, 1))).toEqual({ date: '20261223', close: 53100, auction: false });
    expect(regularCloseOf([])).toBeNull();
  });
  it('a row takes the regular close with the change against its own base', () => {
    const r = withRegularClose({ price: 54100, change: 2700, changePct: 5.25 }, 53200);
    expect(r).toEqual({ price: 53200, change: 1800, changePct: 3.5 });
    const same = { price: 53200, change: 1800, changePct: 3.5 };
    expect(withRegularClose(same, 53200)).toBe(same);
  });
  it('KRX minutes end at the 15:30 bar', () => {
    const bars = regularMinutes(MIN_ROWS.map((o) => ({ t: Date.UTC(2026, 11, 23, +o.stck_cntg_hour.slice(0, 2) - 9, +o.stck_cntg_hour.slice(2, 4)), o: 1, h: 1, l: 1, c: +o.stck_prpr, v: 0 })));
    expect(bars.map((b) => hm(b.t))).toEqual(['15:29', '15:30']);
  });
  it('stock day rows carry the official previous close r', () => {
    const un = dailyRowsToBars(DAY('UN'), true);
    expect(un.map((b) => [b.c, b.r])).toEqual([[52100, 47150], [51000, 51400], [54100, 51400]]);
    expect(dailyRowsToBars(DAY('UN')).some((b) => b.r !== undefined)).toBe(false);
  });
});

describe('[2026-12-23] KisMarket - 정규장 종가 기준 for KRX symbols', () => {
  it('after the close: watchlist, quote, day chart and minute chart all show 53,200 / +3.50 %', async () => {
    at('2026-12-23T21:39:00');
    const s = server();
    const m = market(s);
    const [row] = await m.multi(['073490']);
    expect([row.price, row.change, row.changePct]).toEqual([53200, 1800, 3.5]);
    const q = await m.quote('073490');
    expect([q.price, q.change, q.changePct, q.prevClose]).toEqual([53200, 1800, 3.5, 51400]);
    expect(s.count('inquire_time_itemchartprice')).toBe(1); // one regular-close call per symbol and phase
    const day = await m.chart({ code: '073490', kind: 'day', n: 1 });
    expect(s.calls.filter((c) => c.api === 'inquire_daily_itemchartprice').every((c) => c.p.FID_COND_MRKT_DIV_CODE === 'J')).toBe(true);
    const last = day.bars[day.bars.length - 1];
    const prev = day.bars[day.bars.length - 2];
    expect([last.c, last.r, prev.c]).toEqual([53200, 51400, 51400]);
    const min = await m.chart({ code: '073490', kind: 'min', n: 1, days: 1 });
    const lm = min.bars[min.bars.length - 1];
    expect([hm(lm.t), lm.c]).toEqual(['15:30', 53200]);
  });

  it('in the regular session of an open day: KIS prices as they are, no extra call', async () => {
    at('2026-12-23T11:00:00');
    const s = server();
    const [row] = await market(s).multi(['073490']);
    expect(row.price).toBe(54100);
    expect(s.count('inquire_time_itemchartprice')).toBe(0);
  });

  it('a weekday holiday counts as closed (chk_holiday opnd_yn N)', async () => {
    at('2026-12-25T11:00:00');
    const s = server({ holiday: true });
    const [row] = await market(s).multi(['073490']);
    expect(row.price).toBe(53200);
  });

  it('an NXT symbol keeps KIS / UN prices', async () => {
    at('2026-12-23T21:39:00');
    const s = server({ nxt: true });
    const m = market(s, true);
    const [row] = await m.multi(['073490']);
    expect(row.price).toBe(54100);
    await m.chart({ code: '073490', kind: 'day', n: 1 });
    expect(s.calls.some((c) => c.api === 'inquire_daily_itemchartprice' && c.p.FID_COND_MRKT_DIV_CODE === 'UN')).toBe(true);
  });

  it('(Copilot 12-23) right after 15:30 without the 15:30 bar: asked again a minute later, then the auction close is kept', async () => {
    at('2026-12-23T15:31:05');
    let built = false;
    const s = server({ minRows: () => (built ? MIN_ROWS : MIN_ROWS.slice(0, 1)) });
    const m = market(s);
    expect((await m.multi(['073490']))[0].price).toBe(53100);              // the last trade so far
    vi.setSystemTime(new Date('2026-12-23T15:31:35+09:00'));
    await m.multi(['073490']);
    expect(s.count('inquire_time_itemchartprice')).toBe(1);                  // within the minute: no new call
    built = true;
    vi.setSystemTime(new Date('2026-12-23T15:32:10+09:00'));
    expect((await m.multi(['073490']))[0].price).toBe(53200);
    vi.setSystemTime(new Date('2026-12-23T17:00:00+09:00'));
    await m.multi(['073490']);
    expect(s.count('inquire_time_itemchartprice')).toBe(2);                  // the auction close stays for the evening
  });

  it('(Copilot 12-23) a failed regular-close call is not asked again on every refresh (one minute back-off)', async () => {
    at('2026-12-23T21:39:00');
    let down = true;
    const s = server({ minFail: () => down });
    const m = market(s);
    expect((await m.multi(['073490']))[0].price).toBe(54100);              // KIS price kept while unknown
    vi.setSystemTime(new Date('2026-12-23T21:39:30+09:00'));
    await m.multi(['073490']);
    expect(s.count('inquire_time_itemchartprice')).toBe(1);
    down = false;
    vi.setSystemTime(new Date('2026-12-23T21:40:05+09:00'));
    expect((await m.multi(['073490']))[0].price).toBe(53200);
  });

  it('(Copilot 12-23) a code the stock master does not know: the chart\'s NXT lookup decides, as for its day chart', async () => {
    at('2026-12-23T21:39:00');
    const s = server({ nxt: true });
    const m = new KisMarket(s.client as never, () => undefined, null);
    expect((await m.multi(['073490']))[0].price).toBe(54100);              // NXT: kept
    expect(s.count('search_stock_info')).toBe(1);
    const k = server({ nxt: false });
    expect((await new KisMarket(k.client as never, () => undefined, null).multi(['073490']))[0].price).toBe(53200);
  });

  it('a KRX symbol day chart cached with UN is loaded again with J', async () => {
    at('2026-12-23T21:39:00');
    const disk = new MemStore();
    const unBars = dailyRowsToBars(DAY('UN'));
    disk.put('real_073490|D|', { bars: unBars, at: Date.now(), name: 'x', days: 1, mk: 'UN' });
    const s = server();
    const day = await market(s, false, disk).chart({ code: '073490', kind: 'day', n: 1 });
    expect(day.bars.find((b) => new Date(b.t + 9 * 3600000).toISOString().startsWith('2026-12-22'))?.c).toBe(51400);
    expect(s.calls.some((c) => c.api === 'inquire_daily_itemchartprice' && c.p.FID_COND_MRKT_DIV_CODE === 'J')).toBe(true);
  });
});
