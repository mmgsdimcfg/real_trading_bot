/*
 * Update log
 * - [2026-11-12] type=test - NXT: NXT master parsing, NXT-only hours, per-code market codes of the multi-price request, the watchlist
 *   asking NX for NXT symbols only while KRX is closed (real server), the KRX fallback of a symbol without an NX price, and the
 *   current price / order book using UN for NXT symbols with a J fallback
 * - [2026-12-20] type=test - (user: 관심목록 거래량 != 차트) NXT symbols of the real server: UN rows in KRX hours (J fallback), NX price +
 *   UN day totals (volume / amount / open / high / low) in NXT-only hours, as the daily chart's UN bars
 */

import { afterEach, describe, expect, it, vi } from 'vitest';

vi.mock('electron', () => ({ app: { getPath: () => '.' }, safeStorage: {} }));

import { multPriceParams, nxtOnlyHours, parseNxtCodes } from '../src/shared/kis';
import { KisMarket } from '../src/main/kisMarket';
import { KisError } from '../src/main/kisClient';

/** KST wall time -> the fake system time */
const at = (hhmm: string) => vi.setSystemTime(new Date(`2026-11-12T${hhmm}:00+09:00`));

const NXT = new Set(['010060', '241560']);
const hint = (c: string) => NXT.has(c);

/** fake KIS client: records every call; multi-price rows per market code. fail: true = a KIS error (market not served), 'net' = a
 *  network error, another string = that KIS error code (EGW00201 rate limit). unPartial: codes whose UN row has no open / low / amount */
function fake(env: 'real' | 'paper', price: (code: string, mk: string) => number | null, fail: (api: string, mk: string) => boolean | string = () => false,
  unPartial: Set<string> = new Set()) {
  const calls: { api: string; params: Record<string, string> }[] = [];
  const lookups: string[] = [];
  const client = {
    env,
    get: async (api: string, params: Record<string, string>) => {
      // [2026-12-23] the regular-close lookups of KRX symbols outside the regular session (regularClose.test.ts) are not counted here:
      // no minute rows = the KIS price is kept
      if (api === 'chk_holiday') return { output: [{ bass_dt: params.BASS_DT, opnd_yn: 'Y' }] };
      if (api === 'inquire_time_itemchartprice') return { output2: [] };
      // (Copilot 12-23) the watchlist's KRX / NXT decision now asks the chart's NXT lookup (cached) - counted in `lookups`
      if (api === 'search_stock_info') {
        lookups.push(params.PDNO);
        return { output: { cptt_trad_tr_psbl_yn: 'Y', nxt_tr_stop_yn: 'N' } };
      }
      calls.push({ api, params });
      const mk = params.FID_COND_MRKT_DIV_CODE || '';
      const f = fail(api, mk);
      if (f === 'net') throw new Error('fetch failed');
      if (typeof f === 'string') throw new KisError(f, f);
      if (f) throw new KisError('not served', 'OPSQ0002');
      if (api === 'intstock_multprice') {
        const output = [];
        for (let i = 1; i <= 30; i++) {
          const code = params[`FID_INPUT_ISCD_${i}`];
          if (!code) break;
          const p = price(code, params[`FID_COND_MRKT_DIV_CODE_${i}`]);
          const m = params[`FID_COND_MRKT_DIV_CODE_${i}`];
          // day totals per market: KRX 200 + NXT 100 = UN 300 (086450 on 12-18: 164,034 + 71,949 = 235,983)
          const vol = m === 'UN' ? '300' : m === 'NX' ? '100' : '200';
          // every other field differs per market too (J 1 / NX 2 / UN 3): the merge is checked field by field
          const k = m === 'UN' ? 3 : m === 'NX' ? 2 : 1;
          const part = m === 'UN' && unPartial.has(code);
          if (p !== null) output.push({ inter_shrn_iscd: code, inter_kor_isnm: code, inter2_prpr: String(p), inter2_prdy_vrss: String(10 * k), prdy_vrss_sign: '2',
            prdy_ctrt: String(k), acml_vol: vol, inter2_hgpr: String(980 + 10 * k), inter2_askp: String(p + k), inter2_bidp: String(p - k),
            ...(part ? {} : { acml_tr_pbmn: vol + '000', inter2_oprc: String(900 + k), inter2_lwpr: String(800 + k) }) });
        }
        return { output };
      }
      if (api === 'search_stock_info') return { output: { cptt_trad_tr_psbl_yn: 'Y', nxt_tr_stop_yn: 'N' } };
      if (api === 'inquire_price') return { output: { stck_prpr: mk === 'UN' ? '207500' : '196600', prdy_vrss: '0', prdy_vrss_sign: '3', prdy_ctrt: '0' } };
      if (api === 'inquire_asking_price_exp_ccn') return { output1: mk === 'UN' ? { askp1: '207600', bidp1: '207500' } : { askp1: '196700', bidp1: '196600' }, output2: {} };
      return { output: [] };
    },
  };
  return { calls, lookups, market: new KisMarket(client as never, hint) };
}

afterEach(() => vi.useRealTimers());

describe('NXT helpers', () => {
  it('reads the codes of an NXT master file', () => {
    const text = ['000070   KR7000070003삼양홀딩스   ST3', '0008Z0   KR70008Z0005에스엔시스   ST2', '', 'bad row'].join('\n');
    expect(parseNxtCodes(text)).toEqual(['000070', '0008Z0']);
  });

  it('NXT-only hours: before 09:00 and from 15:40', () => {
    expect(nxtOnlyHours('0805')).toBe(true);
    expect(nxtOnlyHours('0859')).toBe(true);
    expect(nxtOnlyHours('0900')).toBe(false);
    expect(nxtOnlyHours('1530')).toBe(false);
    expect(nxtOnlyHours('1540')).toBe(true);
    expect(nxtOnlyHours('1959')).toBe(true);
  });

  it('multi-price params take a market code per symbol', () => {
    const p = multPriceParams(['010060', '006360'], (c) => (c === '010060' ? 'NX' : 'J'));
    expect(p.FID_COND_MRKT_DIV_CODE_1).toBe('NX');
    expect(p.FID_COND_MRKT_DIV_CODE_2).toBe('J');
  });
});

describe('watchlist prices in NXT hours', () => {
  it('asks NX for NXT symbols before the KRX open, J for the others, in one call - then UN for their day totals', async () => {
    vi.useFakeTimers();
    at('08:05');
    const { calls, market } = fake('real', (_c, mk) => (mk === 'NX' ? 207500 : mk === 'UN' ? 196600 : 196600));
    const rows = await market.multi(['010060', '006360', '241560']);
    expect(calls).toHaveLength(2);
    expect(calls[0].params).toMatchObject({ FID_COND_MRKT_DIV_CODE_1: 'NX', FID_COND_MRKT_DIV_CODE_2: 'J', FID_COND_MRKT_DIV_CODE_3: 'NX' });
    expect(calls[1].params).toEqual({ FID_COND_MRKT_DIV_CODE_1: 'UN', FID_INPUT_ISCD_1: '010060', FID_COND_MRKT_DIV_CODE_2: 'UN', FID_INPUT_ISCD_2: '241560' });
    // (user 2026-12-20) price = the latest NXT trade; volume / amount / high = the integrated day, as the daily chart
    expect(rows.map((r) => [r.code, r.price, r.volume, r.amount, r.high])).toEqual([
      ['010060', 207500, 300, 300000, 1010],
      ['006360', 196600, 200, 200000, 990],
      ['241560', 207500, 300, 300000, 1010],
    ]);
    // (Codex volume review 1) day totals from UN (volume / amount / open / high / low); the latest trade from NX (price / change /
    // change % / ask / bid); the J symbol untouched
    const f = (r: (typeof rows)[number]) => [r.price, r.change, r.changePct, r.ask, r.bid, r.volume, r.amount, r.open, r.high, r.low];
    expect(f(rows[0])).toEqual([207500, 20, 2, 207502, 207498, 300, 300000, 903, 1010, 803]);
    expect(f(rows[1])).toEqual([196600, 10, 1, 196601, 196599, 200, 200000, 901, 990, 801]);
  });

  it('(Codex volume review 1) a partial UN row keeps the NX open / low / amount; volume / high from UN', async () => {
    vi.useFakeTimers();
    at('08:05');
    const { market } = fake('real', (_c, mk) => (mk === 'NX' ? 207500 : 196600), () => false, new Set(['010060']));
    const [r] = await market.multi(['010060']);
    expect([r.price, r.change, r.ask, r.bid, r.volume, r.high, r.open, r.low, r.amount]).toEqual([207500, 20, 207502, 207498, 300, 1010, 902, 802, 100000]);
  });

  it('(Codex volume review 1/2) an NXT symbol on KRX for a minute (no NX price): its J row + the UN day totals, in any chunk', async () => {
    vi.useFakeTimers();
    at('08:05');
    let noNx = true;
    // J / NX / UN prices all differ: the row shown must not depend on the chunk
    const { calls, market } = fake('real', (c, mk) => (mk === 'NX' ? (c === '241560' && noNx ? null : 207500) : mk === 'UN' ? 53000 : 52800));
    await market.multi(['010060', '241560']);                    // 241560: no NX price -> KRX for the next minute
    noNx = false;
    const n0 = calls.length;
    const rows = await market.multi(['010060', '241560']);
    expect(calls[n0].params).toMatchObject({ FID_COND_MRKT_DIV_CODE_1: 'NX', FID_COND_MRKT_DIV_CODE_2: 'J' });
    expect(calls[calls.length - 1].params).toEqual({ FID_COND_MRKT_DIV_CODE_1: 'UN', FID_INPUT_ISCD_1: '010060', FID_COND_MRKT_DIV_CODE_2: 'UN', FID_INPUT_ISCD_2: '241560' });
    const f = (r: (typeof rows)[number]) => [r.price, r.change, r.changePct, r.ask, r.bid, r.volume, r.amount, r.open, r.high, r.low];
    expect(f(rows[0])).toEqual([207500, 20, 2, 207502, 207498, 300, 300000, 903, 1010, 803]);
    const cool = [52800, 10, 1, 52801, 52799, 300, 300000, 903, 1010, 803];   // J price / change / ask / bid, UN totals
    expect(f(rows[1])).toEqual(cool);
    // alone in its chunk: the same row (a J call, then the UN totals)
    const n1 = calls.length;
    const alone = await market.multi(['241560']);
    expect(calls.slice(n1).map((c) => [c.params.FID_COND_MRKT_DIV_CODE_1, c.params.FID_INPUT_ISCD_1])).toEqual([['J', '241560'], ['UN', '241560']]);
    expect(alone.map(f)).toEqual([cool]);
    // with a non-NXT symbol only: the same
    const mixed = await market.multi(['006360', '241560']);
    expect(mixed.map(f)).toEqual([[52800, 10, 1, 52801, 52799, 200, 200000, 901, 990, 801], cool]);
    // (Codex volume review 4) a J-only call with a missing row: no second J call, UN totals for the rows it has
    const part = fake('real', (c, mk) => (mk === 'J' && c === '010060' ? null : mk === 'UN' ? 53000 : 52800));
    const pm = part.market as unknown as { nxSkip: Map<string, number> };
    pm.nxSkip.set('241560', Date.now() + 60000);
    pm.nxSkip.set('010060', Date.now() + 60000);
    const prow = await part.market.multi(['010060', '241560']);
    expect(part.calls.map((c) => [c.params.FID_COND_MRKT_DIV_CODE_1, c.params.FID_INPUT_ISCD_1, c.params.FID_INPUT_ISCD_2])).toEqual([['J', '010060', '241560'], ['UN', '241560', undefined]]);
    expect(prow.map((r) => [r.code, r.price, r.volume])).toEqual([['241560', 52800, 300]]);
    // a failed J-only call: no second call now
    const fl = fake('real', () => 52800, (api) => api === 'intstock_multprice' && 'EGW00201');
    (fl.market as unknown as { nxSkip: Map<string, number> }).nxSkip.set('241560', Date.now() + 60000);
    await expect(fl.market.multi(['241560'])).rejects.toThrow();
    expect(fl.calls).toHaveLength(1);
  });

  it('(Codex volume review 3) NXT hours: a rate-limited NX call -> the kept NX rows (with their UN totals), no UN call now', async () => {
    vi.useFakeTimers();
    at('08:05');
    let limit: boolean | string = false;
    const { calls, market } = fake('real', (_c, mk) => (mk === 'NX' ? 207500 : 196600), (api) => api === 'intstock_multprice' && limit);
    expect((await market.multi(['010060', '241560'])).map((r) => r.volume)).toEqual([300, 300]);
    for (const err of ['EGW00201', 'net']) {
      limit = err;
      vi.setSystemTime(Date.now() + 3000);
      const n0 = calls.length;
      const rows = await market.multi(['010060', '241560']);
      expect(calls.slice(n0).map((c) => c.params.FID_COND_MRKT_DIV_CODE_1)).toEqual(['NX']);   // the failed NX call only
      expect(rows.map((r) => [r.price, r.volume, r.high])).toEqual([[207500, 300, 1010], [207500, 300, 1010]]);
    }
  });

  it('(Codex volume review 6) NXT hours: a rate-limited UN totals call stops the UN calls of the later chunks of that refresh', async () => {
    vi.useFakeTimers();
    at('08:05');
    const codes = Array.from({ length: 35 }, (_, i) => (i === 0 ? '010060' : i === 31 ? '241560' : String(100000 + i)));
    for (const err of ['EGW00201', 'net']) {
      const { calls, market } = fake('real', (_c, mk) => (mk === 'NX' ? 207500 : 196600), (api, _mk) => api === 'intstock_multprice' && calls.length > 0 && calls[calls.length - 1].params.FID_COND_MRKT_DIV_CODE_1 === 'UN' && err);
      const rows = await market.multi(codes);
      // chunk 1: NX, UN (fails); chunk 2: NX only
      expect(calls.map((c) => c.params.FID_COND_MRKT_DIV_CODE_1)).toEqual(['NX', 'UN', 'J']);
      expect(calls[2].params.FID_COND_MRKT_DIV_CODE_2).toBe('NX');
      expect(rows.find((r) => r.code === '241560')!.volume).toBe(100);
      // the next refresh tries UN again
      const n0 = calls.length;
      await market.multi(['241560']);
      expect(calls.slice(n0).map((c) => c.params.FID_COND_MRKT_DIV_CODE_1)).toEqual(['NX', 'UN']);
    }
  });

  it('(Codex volume review 1) KRX hours: a rate-limited or network-failed UN call asks nothing more now (the next poll tries again)', async () => {
    vi.useFakeTimers();
    at('10:00');
    for (const err of ['EGW00201', 'net']) {
      const { calls, market } = fake('real', () => 1000, (api, _mk) => api === 'intstock_multprice' && err);
      await expect(market.multi(['010060', '006360'])).rejects.toThrow();
      expect(calls.map((c) => c.params.FID_COND_MRKT_DIV_CODE_1)).toEqual(['UN']);   // no J request right after the limit
    }
  });

  it('a failed UN totals call keeps the NX rows', async () => {
    vi.useFakeTimers();
    at('16:00');
    let n = 0;
    const { calls, market } = fake('real', (_c, mk) => (mk === 'NX' ? 207500 : 196600), (api) => api === 'intstock_multprice' && n++ === 1);
    const rows = await market.multi(['010060']);
    expect(calls.map((c) => c.params.FID_COND_MRKT_DIV_CODE_1)).toEqual(['NX', 'UN']);
    expect(rows.map((r) => [r.price, r.volume])).toEqual([[207500, 100]]);
  });

  it('KRX hours: UN for NXT symbols (the chart\'s market), J for the others; J when UN fails; J on the paper server', async () => {
    vi.useFakeTimers();
    at('10:00');
    const open = fake('real', () => 1000);
    const rows = await open.market.multi(['010060', '006360']);
    expect(open.calls).toHaveLength(1);
    expect(open.calls[0].params).toMatchObject({ FID_COND_MRKT_DIV_CODE_1: 'UN', FID_COND_MRKT_DIV_CODE_2: 'J' });
    expect(rows.map((r) => r.volume)).toEqual([300, 200]);
    // the UN call fails: the whole chunk on J
    let n = 0;
    const failing = fake('real', () => 1000, (api) => api === 'intstock_multprice' && n++ === 0);
    const rows2 = await failing.market.multi(['010060', '006360']);
    expect(failing.calls.map((c) => c.params.FID_COND_MRKT_DIV_CODE_1)).toEqual(['UN', 'J']);
    expect(rows2.map((r) => r.volume)).toEqual([200, 200]);
    // an NXT symbol without a UN price: asked with J (the others are not asked again)
    const noUn = fake('real', (c, mk) => (mk === 'UN' ? null : 1000));
    const rows3 = await noUn.market.multi(['010060', '006360']);
    expect(noUn.calls[1].params).toEqual({ FID_COND_MRKT_DIV_CODE_1: 'J', FID_INPUT_ISCD_1: '010060' });
    expect(rows3.map((r) => [r.code, r.volume])).toEqual([['010060', 200], ['006360', 200]]);
    // (Codex volume review 5) the UN answer lacks only the non-NXT symbol's J row: no second J call
    const noJ = fake('real', (c, mk) => (mk === 'J' && c === '006360' ? null : 1000));
    const rows4 = await noJ.market.multi(['010060', '006360']);
    expect(noJ.calls).toHaveLength(1);
    expect(rows4.map((r) => [r.code, r.volume])).toEqual([['010060', 300]]);
    // only non-NXT symbols: one J call as before
    const plain = fake('real', () => 1000);
    await plain.market.multi(['006360']);
    expect(plain.calls.map((c) => c.params.FID_COND_MRKT_DIV_CODE_1)).toEqual(['J']);
    at('08:05');
    const paper = fake('paper', () => 1000);
    await paper.market.multi(['010060']);
    expect(paper.calls.map((c) => c.params.FID_COND_MRKT_DIV_CODE_1)).toEqual(['J']);
  });

  it('after the KRX close NX is used again from 15:40', async () => {
    vi.useFakeTimers();
    at('15:35');
    const a = fake('real', () => 1000);
    await a.market.multi(['010060']);
    expect(a.calls[0].params.FID_COND_MRKT_DIV_CODE_1).toBe('UN');
    at('15:45');
    const b = fake('real', () => 1000);
    await b.market.multi(['010060']);
    expect(b.calls[0].params.FID_COND_MRKT_DIV_CODE_1).toBe('NX');
  });

  it('a symbol without an NX price gets its KRX row and is asked with J for the next minute', async () => {
    vi.useFakeTimers();
    at('08:05');
    const { calls, market } = fake('real', (c, mk) => (mk === 'NX' && c === '241560' ? null : mk === 'NX' ? 207500 : 52800));
    const rows = await market.multi(['010060', '241560']);
    expect(calls).toHaveLength(3); // NX request, the KRX request for the missing row, the UN day totals
    expect(rows.map((r) => [r.code, r.price])).toEqual([
      ['010060', 207500],
      ['241560', 52800],
    ]);
    const n1 = calls.length;
    await market.multi(['010060', '241560']);
    expect(calls[n1].params).toMatchObject({ FID_COND_MRKT_DIV_CODE_1: 'NX', FID_COND_MRKT_DIV_CODE_2: 'J' });
    vi.setSystemTime(Date.now() + 61000);
    const n2 = calls.length;
    await market.multi(['010060', '241560']);
    expect(calls[n2].params.FID_COND_MRKT_DIV_CODE_2).toBe('NX'); // tried again after a minute
  });

  it('an NX request that fails falls back to KRX for the whole request', async () => {
    vi.useFakeTimers();
    at('08:05');
    let n = 0;
    const { market } = fake(
      'real',
      () => 196600,
      (api) => api === 'intstock_multprice' && n++ === 0,
    );
    const rows = await market.multi(['010060', '006360']);
    expect(rows.map((r) => r.price)).toEqual([196600, 196600]);
  });

  // [2026-12-02] (user 2026-12-02) the watchlist went to yesterday's close / 0 change before 09:00 after one failed NX call
  it('a failed NX call keeps the last NX row and asks NX again on the next poll', async () => {
    vi.useFakeTimers();
    at('08:05');
    let failNext = false;
    const { calls, market } = fake(
      'real',
      (_c, mk) => (mk === 'NX' ? 207500 : 196600),
      (api, _mk) => api === 'intstock_multprice' && failNext && !(failNext = false),
    );
    const first = await market.multi(['010060', '006360']);
    const readAt = Date.now();
    expect(first.every((r) => r.at === undefined)).toBe(true); // fresh rows carry no time
    failNext = true;
    vi.setSystemTime(Date.now() + 3000);
    const rows = await market.multi(['010060', '006360']);
    expect(rows.map((r) => [r.code, r.price])).toEqual([
      ['010060', 207500], // the NX row of the call before, not KRX's yesterday close
      ['006360', 196600],
    ]);
    // [2026-12-16] the kept row says when it was read (the 잔고 "실시간" switch lets a newer tick win over it)
    expect(rows[0].at).toBe(readAt);
    expect(rows[1].at).toBeUndefined();
    vi.setSystemTime(Date.now() + 3000);
    const n0 = calls.length;
    await market.multi(['010060', '006360']);
    expect(calls[n0].params.FID_COND_MRKT_DIV_CODE_1).toBe('NX'); // no minute on KRX
  });

  it('an NX row older than 10 minutes is not reused - KRX row then, NX asked again next time', async () => {
    vi.useFakeTimers();
    at('08:05');
    let failNext = false;
    const { calls, market } = fake(
      'real',
      (_c, mk) => (mk === 'NX' ? 207500 : 196600),
      (api) => api === 'intstock_multprice' && failNext && !(failNext = false),
    );
    await market.multi(['010060']);
    failNext = true;
    vi.setSystemTime(Date.now() + 11 * 60000);
    expect((await market.multi(['010060']))[0].price).toBe(196600);
    const n0 = calls.length;
    await market.multi(['010060']);
    expect(calls[n0].params.FID_COND_MRKT_DIV_CODE_1).toBe('NX');
  });
});

describe('current price / order book of NXT symbols', () => {
  it('use the combined market on the real server', async () => {
    const { calls, market } = fake('real', () => 1);
    expect((await market.quote('010060')).price).toBe(207500);
    expect((await market.orderbook('010060')).asks[0][0]).toBe(207600);
    expect(calls.filter((c) => c.api !== 'search_stock_info').map((c) => c.params.FID_COND_MRKT_DIV_CODE)).toEqual(['UN', 'UN']);
  });

  it('fall back to KRX when the combined market is not served', async () => {
    const { market } = fake(
      'real',
      () => 1,
      (_api, mk) => mk === 'UN',
    );
    expect((await market.quote('010060')).price).toBe(196600);
    expect((await market.orderbook('010060')).bids[0][0]).toBe(196600);
  });

  it('other symbols and the paper server ask KRX only, without the NXT lookup', async () => {
    const real = fake('real', () => 1);
    await real.market.quote('006360');
    expect(real.calls.map((c) => [c.api, c.params.FID_COND_MRKT_DIV_CODE])).toEqual([['inquire_price', 'J']]);
    const paper = fake('paper', () => 1);
    await paper.market.quote('010060');
    expect(paper.calls.map((c) => [c.api, c.params.FID_COND_MRKT_DIV_CODE])).toEqual([['inquire_price', 'J']]);
  });
});
