import { describe, expect, it } from 'vitest';
import { retOverMinutes } from '../src/shared/market';

const T0 = Date.UTC(2026, 10, 26, 0, 0); // 09:00 KST
const bar = (min: number, c: number) => ({ t: T0 + min * 60_000, c });

describe('retOverMinutes (index window Nasdaq-100 ETF card)', () => {
  const bars = Array.from({ length: 41 }, (_, i) => bar(i, 100 + i)); // 09:00 .. 09:40
  const now = T0 + 40 * 60_000 + 30_000;
  it('compares the newest close with the close N minutes earlier', () => {
    expect(retOverMinutes(bars, 5, now)).toBeCloseTo((140 / 135 - 1) * 100, 6);
    expect(retOverMinutes(bars, 30, now)).toBeCloseTo((140 / 110 - 1) * 100, 6);
  });
  it('is empty before the day has that much history', () => {
    expect(retOverMinutes(bars.slice(0, 20), 30, T0 + 19 * 60_000)).toBeNull();
    expect(retOverMinutes([], 5, now)).toBeNull();
  });
  it('never uses bars of the day before', () => {
    const yesterday = Array.from({ length: 30 }, (_, i) => ({ t: T0 - 86_400_000 + (350 + i) * 60_000, c: 90 }));
    expect(retOverMinutes([...yesterday, ...bars.slice(0, 10)], 30, T0 + 9 * 60_000)).toBeNull();
  });
  it('is empty when the newest bar is stale or a bar is missing around the reference time', () => {
    expect(retOverMinutes(bars, 5, now + 20 * 60_000)).toBeNull();
    const gap = bars.filter((b) => b.t < T0 + 20 * 60_000 || b.t > T0 + 38 * 60_000); // 09:20..09:38 missing
    expect(retOverMinutes(gap, 5, now)).toBeNull();
  });
});

import { toNqFutures } from '../src/shared/market';
import { assertInquiry, restEndpoint } from '../src/shared/kis';

describe('E-Mini Nasdaq 100 futures index (KIS 해외지수분봉조회)', () => {
  const o1 = { ovrs_nmix_prdy_vrss: '274.50', prdy_vrss_sign: '2', prdy_ctrt: '1.05', ovrs_nmix_prdy_clpr: '26100.25', ovrs_nmix_prpr: '26374.75', hts_kor_isnm: 'E-Mini Nasdaq 100 지수선물' };
  const rows: Record<string, string>[] = [
    { stck_bsop_date: '20261126', stck_cntg_hour: '131300', optn_prpr: '26374.75', optn_oprc: '26372.50', optn_hgpr: '26377.75', optn_lwpr: '26372.25', cntg_vol: '19' },
    { stck_bsop_date: '20261126', stck_cntg_hour: '131200', optn_prpr: '26370.00', optn_oprc: '26369.00', optn_hgpr: '26373.00', optn_lwpr: '26368.00', cntg_vol: '7' },
    { stck_bsop_date: '', stck_cntg_hour: '131100', optn_prpr: '1' },
    { stck_bsop_date: '20261126', stck_cntg_hour: '131000', optn_prpr: '0' },
  ];
  it('parses the quote and the bars (oldest first, KST)', () => {
    const f = toNqFutures(o1, rows);
    expect(f.value).toBe(26374.75);
    expect(f.change).toBe(274.5);
    expect(f.changePct).toBe(1.05);
    expect(f.bars.map((b) => b.c)).toEqual([26370, 26374.75]);
    expect(f.lastBarAt).toBe(Date.UTC(2026, 10, 26, 4, 13)); // 13:13 KST
  });
  it('a falling sign makes the change negative, empty rows give no bars', () => {
    const f = toNqFutures({ ...o1, prdy_vrss_sign: '5', ovrs_nmix_prdy_vrss: '120.00', prdy_ctrt: '0.46' }, []);
    expect(f.change).toBe(-120);
    expect(f.changePct).toBe(-0.46);
    expect(f.lastBarAt).toBeNull();
  });
  it('is the only path outside domestic-stock the allowlist accepts', () => {
    expect(restEndpoint('inquire_time_indexchartprice').trId).toBe('FHKST03030200');
    expect(() => assertInquiry('/uapi/overseas-price/v1/quotations/inquire-time-indexchartprice', 'FHKST03030200')).not.toThrow();
    expect(() => assertInquiry('/uapi/overseas-price/v1/quotations/price', 'HHDFS00000300')).toThrow();
    expect(() => assertInquiry('/uapi/overseas-stock/v1/trading/order', 'TTTT1002U')).toThrow();
    expect(() => assertInquiry('/uapi/overseas-futureoption/v1/trading/order', 'OTFM3001U')).toThrow();
  });
});

import { indexMinuteRowsToBars, overseasPeriodRowsToBars } from '../src/shared/market';

describe('[2026-11-30] index window bar choice', () => {
  it('domestic index minute rows: bar start times, the 888888 / 999999 summary rows dropped, oldest first', () => {
    const rows: Record<string, string>[] = [
      { stck_bsop_date: '20261130', stck_cntg_hour: '103000', bstp_nmix_prpr: '5082.05', bstp_nmix_oprc: '5097.87', bstp_nmix_hgpr: '5100', bstp_nmix_lwpr: '5080', cntg_vol: '900' },
      { stck_bsop_date: '20261130', stck_cntg_hour: '102500', bstp_nmix_prpr: '5097.01', bstp_nmix_oprc: '5104.35', bstp_nmix_hgpr: '5105', bstp_nmix_lwpr: '5096', cntg_vol: '800' },
      { stck_bsop_date: '20261127', stck_cntg_hour: '999999', bstp_nmix_prpr: '4915.68' },
      { stck_bsop_date: '20261127', stck_cntg_hour: '888888', bstp_nmix_prpr: '4915.68' },
      { stck_bsop_date: '20261127', stck_cntg_hour: '153000', bstp_nmix_prpr: '4915.36', bstp_nmix_oprc: '4907.11' },
    ];
    const bars = indexMinuteRowsToBars(rows);
    expect(bars.map((b) => b.c)).toEqual([4915.36, 5097.01, 5082.05]);
    expect(bars[2].t).toBe(Date.UTC(2026, 10, 30, 1, 30)); // 10:30 KST
    expect(bars[2]).toMatchObject({ o: 5097.87, h: 5100, l: 5080, v: 900 });
    expect(bars[0].h).toBe(4915.36); // a missing high falls back to the close
  });
  it('futures index period rows (해외 기간별시세) -> bars, oldest first', () => {
    const bars = overseasPeriodRowsToBars([
      { stck_bsop_date: '20261130', ovrs_nmix_prpr: '27052.75', ovrs_nmix_oprc: '26824.75', ovrs_nmix_hgpr: '27085.00', ovrs_nmix_lwpr: '26768.25', acml_vol: '33607' },
      { stck_bsop_date: '20261127', ovrs_nmix_prpr: '26765.00', ovrs_nmix_oprc: '26500', ovrs_nmix_hgpr: '26800', ovrs_nmix_lwpr: '26400', acml_vol: '400000' },
      { stck_bsop_date: '', ovrs_nmix_prpr: '1' },
    ]);
    expect(bars.map((b) => b.c)).toEqual([26765, 27052.75]);
    expect(bars[1]).toMatchObject({ o: 26824.75, h: 27085, l: 26768.25, v: 33607, t: Date.UTC(2026, 10, 29, 15) });
  });
  it('the two new inquiries are on the allowlist with their own TRs', () => {
    expect(restEndpoint('inquire_time_indexchartprice_kr')).toMatchObject({ path: '/uapi/domestic-stock/v1/quotations/inquire-time-indexchartprice', trId: 'FHKUP03500200' });
    expect(restEndpoint('inquire_daily_chartprice')).toMatchObject({ path: '/uapi/overseas-price/v1/quotations/inquire-daily-chartprice', trId: 'FHKST03030100' });
  });
});

import { INDEX_INV_MARKET, marketInvestorRowsToDays } from '../src/shared/market';

describe('[2026-11-30] index market investor net buying (시장별 투자자매매동향(일별))', () => {
  it('rows -> days oldest first, amounts in 억원, sign of the index change', () => {
    const rows: Record<string, string>[] = [
      { stck_bsop_date: '20261130', bstp_nmix_prpr: '4915.68', bstp_nmix_prdy_vrss: '204.47', prdy_vrss_sign: '2', prsn_ntby_tr_pbmn: '-1327221', frgn_ntby_tr_pbmn: '1216199', orgn_ntby_tr_pbmn: '-421027' },
      { stck_bsop_date: '20261127', bstp_nmix_prpr: '4711.21', bstp_nmix_prdy_vrss: '-10.5', prdy_vrss_sign: '5', prsn_ntby_tr_pbmn: '100', frgn_ntby_tr_pbmn: '-50', orgn_ntby_tr_pbmn: '0' },
      { stck_bsop_date: '', prsn_ntby_tr_pbmn: '1' },
    ];
    const d = marketInvestorRowsToDays(rows);
    expect(d.map((x) => x.date)).toEqual(['20261127', '20261130']);
    expect(d[1]).toMatchObject({ person: -13272.21, foreign: 12161.99, institution: -4210.27, close: 4915.68, change: 204.47, personAmt: -1327221 });
    expect(d[0].change).toBe(-10.5);
  });
  it('KOSPI200 is asked as a KOSPI sector; the TR is on the allowlist', () => {
    expect(INDEX_INV_MARKET).toEqual({ '0001': 'KSP', '1001': 'KSQ', '2001': 'KSP' });
    expect(restEndpoint('inquire_investor_daily_by_market')).toMatchObject({ path: '/uapi/domestic-stock/v1/quotations/inquire-investor-daily-by-market', trId: 'FHPTJ04040000' });
  });
});

import { INDEX_PGM_MARKET, programDailyRowsToDays, programTodayRowsToMinutes } from '../src/shared/market';
import { programCum, programIntraday } from '../src/shared/indicators';

describe('[2026-11-30] index market program trading (프로그램매매 종합현황)', () => {
  it('daily rows -> 억원 days oldest first', () => {
    const d = programDailyRowsToDays([
      { stck_bsop_date: '20261130', whol_smtn_ntby_tr_pbmn: '941245', nabt_smtn_ntby_tr_pbmn: '953020', arbt_smtn_ntby_tr_pbmn: '-11776' },
      { stck_bsop_date: '20261127', whol_smtn_ntby_tr_pbmn: '-100', nabt_smtn_ntby_tr_pbmn: '-50', arbt_smtn_ntby_tr_pbmn: '-50' },
      { stck_bsop_date: 'x' },
    ]);
    expect(d.map((x) => x.date)).toEqual(['20261127', '20261130']);
    expect(d[1]).toEqual({ date: '20261130', whole: 9412.45, nabt: 9530.2, arbt: -117.76 });
  });
  it('minute rows (newest first) -> the day by minute, oldest first, KST', () => {
    const m = programTodayRowsToMinutes(
      [
        { bsop_hour: '125700', whol_smtn_ntby_tr_pbmn: '941245', nabt_smtn_ntby_tr_pbmn: '953020', arbt_smtn_ntby_tr_pbmn: '-11776' },
        { bsop_hour: '125600', whol_smtn_ntby_tr_pbmn: '900000', nabt_smtn_ntby_tr_pbmn: '900000', arbt_smtn_ntby_tr_pbmn: '0' },
        { bsop_hour: '' },
      ],
      '20261130',
    );
    expect(m.map((x) => x.hm)).toEqual(['1256', '1257']);
    expect(m[1].t).toBe(Date.UTC(2026, 10, 30, 3, 57));
    expect(m[1].whole).toBe(9412.45);
    expect(INDEX_PGM_MARKET).toEqual({ '0001': 'K', '1001': 'Q', '2001': 'K' });
  });
  it('programIntraday: the running total at each bar end, same KST day only, carried over a bar without a row', () => {
    const at = (h: number, mi: number, day = 30) => Date.UTC(2026, 10, day, h - 9, mi);
    const bar = (t: number) => ({ t, o: 1, h: 1, l: 1, c: 1, v: 1 });
    const bars = [bar(at(15, 0, 27)), bar(at(9, 0)), bar(at(9, 5)), bar(at(9, 10))];
    const rows = [
      { t: at(9, 0), whole: 1, nabt: 1, arbt: 0 },
      { t: at(9, 4), whole: 5, nabt: 4, arbt: 1 },
    ];
    const s = programIntraday(bars, rows);
    expect(s.whole.map((v) => (Number.isNaN(v) ? null : v))).toEqual([null, 5, 5, 5]);
    expect(s.arbt[1]).toBe(1);
  });
  it('programCum: summed over the window like the investor pane', () => {
    const day = (d: string) => Date.UTC(+d.slice(0, 4), +d.slice(4, 6) - 1, +d.slice(6, 8)) - 9 * 3600000;
    const bars = ['20261127', '20261130'].map((d) => ({ t: day(d), o: 1, h: 1, l: 1, c: 1, v: 1 }));
    const s = programCum(bars, [
      { date: '20261127', whole: 10, nabt: 8, arbt: 2 },
      { date: '20261130', whole: -3, nabt: -1, arbt: -2 },
    ], 1);
    expect(s.whole).toEqual([10, 7]);
    expect(s.arbt).toEqual([2, 0]);
  });
  it('both TRs are on the allowlist', () => {
    expect(restEndpoint('comp_program_trade_daily')).toMatchObject({ path: '/uapi/domestic-stock/v1/quotations/comp-program-trade-daily', trId: 'FHPPG04600001' });
    expect(restEndpoint('comp_program_trade_today')).toMatchObject({ path: '/uapi/domestic-stock/v1/quotations/comp-program-trade-today', trId: 'FHPPG04600101' });
  });
});

import { INDEX_SECTOR_QUERIES, sectorRowsOf } from '../src/shared/market';

describe('[2026-11-30] index sectors (국내업종 구분별전체시세)', () => {
  const row = (code: string, name: string, pct: string, sign = '2') => ({ bstp_cls_code: code, hts_kor_isnm: name, bstp_nmix_prpr: '100.5', bstp_nmix_prdy_vrss: '1.5', prdy_vrss_sign: sign, bstp_nmix_prdy_ctrt: pct, acml_tr_pbmn: '7104014' });
  it('KOSPI keeps the 0005 - 0030 industries only (no 종합 / size groups / other indexes), code order, signed', () => {
    const r = sectorRowsOf('0001', [row('0001', '종합', '4.80'), row('0002', '대형주', '5.14'), row('0013', '전기·전자', '6.33'), row('0005', '음식료·담배', '0.57', '5'), row('0163', '고배당50', '1.03'), row('0503', 'VKOSPI', '9.08', '5')]);
    expect(r.map((x) => x.code)).toEqual(['0005', '0013']);
    expect(r[0]).toMatchObject({ name: '음식료·담배', changePct: -0.57, change: -1.5, value: 100.5 });
    expect(r[1].amount).toBe(7104014);
  });
  it('KOSDAQ: industries 1005 - 1031 from both calls, once each (소속부 groups / KSQ150 dropped)', () => {
    const r = sectorRowsOf('1001', [row('1028', '전기·전자', '5.00'), row('1015', '오락·문화', '1.18'), row('1042', '우량기업', '3.76'), row('3003', 'KSQ150', '3.67'), row('1028', '전기·전자', '9.99')]);
    expect(r.map((x) => [x.code, x.changePct])).toEqual([['1015', 1.18], ['1028', 5]]);
    expect(INDEX_SECTOR_QUERIES['1001']).toEqual([{ mk: 'Q', blng: '3' }, { mk: 'Q', blng: '1' }]);
  });
  it('KOSPI200: the K-sectors only; an unknown index gives nothing; the TR is on the allowlist', () => {
    const r = sectorRowsOf('2001', [row('2001', 'KOSPI200', '5.15'), row('2013', 'K정보기술', '7.25'), row('2025', 'K200정보기술 레버리지', '14.48'), row('2039', 'K커뮤니케이션서비스', '0.03', '5')]);
    expect(r.map((x) => x.code)).toEqual(['2013', '2039']);
    expect(sectorRowsOf('9999', [row('0013', 'x', '1')])).toEqual([]);
    expect(restEndpoint('inquire_index_category_price')).toMatchObject({ path: '/uapi/domestic-stock/v1/quotations/inquire-index-category-price', trId: 'FHPUP02140000' });
  });
});

import { noteBreadthSample, type Breadth } from '../src/shared/market';
import { breadthDaily, breadthIntraday } from '../src/shared/indicators';

describe('[2026-11-30] market breadth recorded by the app', () => {
  const kst = (d: number, h: number, m: number, s = 0) => Date.UTC(2026, 10, d, h - 9, m, s);
  const c = (up: number, down: number) => ({ up, down, flat: 30, upLimit: 1, downLimit: 0 });
  it('records minutes 09:00 - 15:35 and the day until 18:00, only on the trading day KIS reports', () => {
    const st: Breadth = { date: '', minutes: [], days: [] };
    expect(noteBreadthSample(st, kst(30, 10, 0), c(600, 200), '20261127')).toBe(false); // weekend / holiday: frozen counts of the last session
    expect(noteBreadthSample(st, kst(30, 8, 59), c(600, 200), '20261130')).toBe(false);
    expect(noteBreadthSample(st, kst(30, 10, 0, 5), c(600, 200), '20261130')).toBe(true);
    noteBreadthSample(st, kst(30, 10, 0, 40), c(610, 190), '20261130'); // same minute: replaced
    noteBreadthSample(st, kst(30, 10, 1, 0), c(620, 180), '20261130');
    noteBreadthSample(st, kst(30, 15, 50), c(650, 160), '20261130'); // after the session: the day only
    expect(st.minutes.map((m) => [m.hm, m.up])).toEqual([['1000', 610], ['1001', 620]]);
    expect(st.days).toEqual([{ date: '20261130', up: 650, down: 160, flat: 30, upLimit: 1, downLimit: 0 }]);
    expect(noteBreadthSample(st, kst(30, 18, 1), c(1, 1), '20261130')).toBe(false);
    expect(noteBreadthSample(st, kst(30, 11, 0), { up: 0, down: 0, flat: 0, upLimit: 0, downLimit: 0 }, '20261130')).toBe(false);
  });
  it('a new session day starts new minutes and adds a day', () => {
    const st: Breadth = { date: '20261127', minutes: [{ t: kst(27, 10, 0), hm: '1000', ...c(1, 2) }], days: [{ date: '20261127', ...c(1, 2) }] };
    noteBreadthSample(st, kst(30, 9, 30), c(5, 6), '20261130');
    expect(st.date).toBe('20261130');
    expect(st.minutes.map((m) => m.hm)).toEqual(['0930']);
    expect(st.days.map((d) => d.date)).toEqual(['20261127', '20261130']);
  });
  it('series: minute bars from the samples of the bar day, day bars from the recorded day inside the bar', () => {
    const bar = (t: number) => ({ t, o: 1, h: 1, l: 1, c: 1, v: 1 });
    const m = breadthIntraday([bar(kst(27, 15, 0)), bar(kst(30, 9, 0)), bar(kst(30, 9, 5))], [{ t: kst(30, 9, 2), up: 500, down: 300 }]);
    expect(m.net.map((v) => (Number.isNaN(v) ? null : v))).toEqual([null, 200, 200]);
    const day = (d: number) => bar(kst(d, 0, 0));
    const d = breadthDaily([day(26), day(27), day(30)], [{ date: '20261126', up: 1, down: 2 }, { date: '20261130', up: 7, down: 3 }]);
    expect(d.up.map((v) => (Number.isNaN(v) ? null : v))).toEqual([1, null, 7]);
    expect(d.net[2]).toBe(4);
    expect(restEndpoint('inquire_index_daily_price')).toMatchObject({ path: '/uapi/domestic-stock/v1/quotations/inquire-index-daily-price', trId: 'FHPUP02120000' });
  });
});

import { highLowRowsOf } from '../src/shared/market';
import { adrDays, sampleDaily } from '../src/shared/indicators';

describe('[2026-11-30] market record round 1: 신고·신저, investor minutes, ADR', () => {
  const kst = (d: number, h: number, m: number) => Date.UTC(2026, 10, d, h - 9, m);
  it('highLowRowsOf keeps traded stocks AT the high / low only', () => {
    const r = (code: string, vol: string, hi: string, lo: string, sign = '2') => ({ mksc_shrn_iscd: code, hts_kor_isnm: `n${code}`, stck_prpr: '1000', prdy_vrss_sign: sign, prdy_ctrt: '3.5', acml_vol: vol, hprc_near_rate: hi, lwpr_near_rate: lo });
    const rows = [r('000300', '0', '0.00', '-52.7'), r('005930', '68310', '0.00', '-10'), r('000660', '100', '0.38', '-5'), r('001570', '500', '5', '0.00', '5')];
    expect(highLowRowsOf(rows, false).map((x) => x.code)).toEqual(['005930']);
    expect(highLowRowsOf(rows, true)).toEqual([{ code: '001570', name: 'n001570', price: 1000, changePct: -3.5 }]);
  });
  it('samples of different fields merge into one minute; a new minute carries the fields before it', () => {
    const st: Breadth = { date: '', minutes: [], days: [] };
    noteBreadthSample(st, kst(30, 10, 0), { invP: -10, invF: 8, invO: 2 }, '20261130');
    noteBreadthSample(st, kst(30, 10, 0), { up: 500, down: 300, flat: 20, upLimit: 2, downLimit: 0 }, '20261130');
    noteBreadthSample(st, kst(30, 10, 1), { newHigh: 4, newLow: 1 }, '20261130');
    expect(st.minutes[0]).toMatchObject({ hm: '1000', invP: -10, up: 500 });
    expect(st.minutes[1]).toMatchObject({ hm: '1001', invP: -10, up: 500, newHigh: 4 });
    expect(st.days[0]).toMatchObject({ date: '20261130', invF: 8, up: 500, newLow: 1 });
    expect(noteBreadthSample(st, kst(30, 10, 2), {}, '20261130')).toBe(false);
  });
  it('a minute with only investor fields leaves the counts empty (NaN in the 등락 pane)', () => {
    const st: Breadth = { date: '', minutes: [], days: [] };
    noteBreadthSample(st, kst(30, 9, 1), { invP: 1 }, '20261130');
    const s = breadthIntraday([{ t: kst(30, 9, 1), o: 1, h: 1, l: 1, c: 1, v: 1 }], st.minutes);
    expect(Number.isNaN(s.up[0])).toBe(true);
  });
  it('ADR over the last n recorded days, mapped to day bars', () => {
    const days = Array.from({ length: 4 }, (_, i) => ({ date: `2026112${i + 4}`, up: 100 * (i + 1), down: 100 }));
    const a = adrDays(days, 3);
    expect(a).toEqual([{ date: '20261126', adr: 200 }, { date: '20261127', adr: 300 }]);
    const bars = ['20261126', '20261127'].map((d) => ({ t: Date.UTC(+d.slice(0, 4), +d.slice(4, 6) - 1, +d.slice(6, 8)) - 9 * 3600000, o: 1, h: 1, l: 1, c: 1, v: 1 }));
    expect(sampleDaily(bars, a, ['adr'] as const).adr).toEqual([200, 300]);
    expect(adrDays([{ date: '20261130', up: 1 }], 1)).toEqual([]);
    expect(restEndpoint('near_new_highlow')).toMatchObject({ path: '/uapi/domestic-stock/v1/ranking/near-new-highlow', trId: 'FHPST01870000' });
  });
});

import { futuresRowsToBars, k200FrontCode, toKFutQuote } from '../src/shared/market';
import { alignClose } from '../src/shared/indicators';

describe('[2026-11-30] round 2: KOSPI200 futures, comparison line', () => {
  const kst = (y: number, mo: number, d: number, h = 12) => Date.UTC(y, mo - 1, d, h - 9);
  it('front contract: A01 + year digit + quarter month, rolled after the second Thursday', () => {
    expect(k200FrontCode(kst(2026, 11, 30))).toEqual({ code: 'A01612', expiry: '20261210' });
    expect(k200FrontCode(kst(2026, 12, 10)).code).toBe('A01612');
    expect(k200FrontCode(kst(2026, 12, 11))).toEqual({ code: 'A01703', expiry: '20270311' });
    expect(k200FrontCode(kst(2027, 1, 5)).code).toBe('A01703');
    expect(k200FrontCode(kst(2027, 4, 1))).toEqual({ code: 'A01706', expiry: '20270610' });
  });
  it('futures quote and bars', () => {
    const q = toKFutQuote('A01612', { hts_kor_isnm: 'F 202612', futs_prpr: '798.45', futs_prdy_vrss: '41.30', prdy_vrss_sign: '2', futs_prdy_clpr: '757.15', futs_prdy_ctrt: '5.45', mrkt_basis: '-0.05', basis: '0.82', dprt: '-0.11', hts_otst_stpl_qty: '175271', otst_stpl_qty_icdc: '-2308', futs_last_tr_date: '20261210' }, { bstp_nmix_prpr: '798.50' }, '20261130');
    expect(q).toMatchObject({ value: 798.45, change: 41.3, prevClose: 757.15, basis: -0.05, theoBasis: 0.82, spot: 798.5, openIntChg: -2308, daysLeft: 10 });
    const b = futuresRowsToBars([
      { stck_bsop_date: '20261130', stck_cntg_hour: '135700', futs_prpr: '798.45', futs_oprc: '798.85', futs_hgpr: '799.00', futs_lwpr: '798.45', cntg_vol: '116' },
      { stck_bsop_date: '20261130', stck_cntg_hour: '135600', futs_prpr: '798.85', futs_oprc: '798', futs_hgpr: '799', futs_lwpr: '797', cntg_vol: '50' },
      { stck_bsop_date: '20261127', futs_prpr: '757', futs_oprc: '750', futs_hgpr: '760', futs_lwpr: '749', acml_vol: '9000' },
    ]);
    expect(b.map((x) => [x.t, x.c, x.v])).toEqual([[kst(2026, 11, 27, 0), 757, 9000], [Date.UTC(2026, 10, 30, 4, 56), 798.85, 50], [Date.UTC(2026, 10, 30, 4, 57), 798.45, 116]]);
  });
  it('alignClose: the newest other bar before the next bar; same KST day for minutes', () => {
    const bar = (t: number, c: number) => ({ t, o: c, h: c, l: c, c, v: 0 });
    const main = [bar(kst(2026, 11, 27, 15), 1), bar(kst(2026, 11, 30, 9), 1), bar(kst(2026, 11, 30, 10), 1)];
    const other = [bar(kst(2026, 11, 30, 9), 10), bar(kst(2026, 11, 30, 9) + 600000, 11)];
    expect(alignClose(main, other, true).map((v) => (Number.isNaN(v) ? null : v))).toEqual([null, 11, 11]);
    expect(alignClose(main, [bar(kst(2026, 11, 26, 15), 5)], false)).toEqual([5, 5, 5]);
    expect(restEndpoint('fo_inquire_price')).toMatchObject({ trId: 'FHMIF10000000' });
    expect(() => assertInquiry('/uapi/domestic-futureoption/v1/trading/order', 'TTTO1101U')).toThrow();
  });
});

import { expPhase, fundsRowsOf, toExpIndex, viRowsOf } from '../src/shared/market';
import { sumDaily } from '../src/shared/indicators';

describe('[2026-11-30] round 3: funds, amounts, expected index, VI', () => {
  it('funds rows (억원) oldest first', () => {
    const d = fundsRowsOf([
      { bsop_date: '20261125', cust_dpmn_amt: '835107', crdt_loan_rmnd: '254123', uncl_amt: '10084', futs_tfam_amt: '316081' },
      { bsop_date: '20261124', cust_dpmn_amt: '820497', crdt_loan_rmnd: '250000', uncl_amt: '9000', futs_tfam_amt: '300000' },
      { bsop_date: '' },
    ]);
    expect(d.map((x) => [x.date, x.deposit, x.credit])).toEqual([['20261124', 820497, 250000], ['20261125', 835107, 254123]]);
  });
  it('expected index only with a value; auction windows', () => {
    expect(toExpIndex({ bstp_nmix_prpr: '5026.52', bstp_nmix_prdy_vrss: '110.84', prdy_vrss_sign: '2', prdy_ctrt: '2.25', ascn_issu_cnt: '520', down_issu_cnt: '184', stnr_issu_cnt: '130' }, 'open')).toEqual({ phase: 'open', value: 5026.52, change: 110.84, changePct: 2.25, up: 520, down: 184, flat: 130 });
    expect(toExpIndex({ bstp_nmix_prpr: '0.00' }, 'close')).toBeNull();
    expect([expPhase('0829'), expPhase('0830'), expPhase('0859'), expPhase('0900'), expPhase('1525'), expPhase('1530')]).toEqual(['', 'open', 'open', '', 'close', '']);
  });
  it('VI rows newest first, active flag', () => {
    const v = viRowsOf([
      { hts_kor_isnm: '아티스트컴퍼니', mksc_shrn_iscd: '321820', vi_cls_code: 'N', cntg_vi_hour: '131525', vi_cncl_hour: '131740', vi_kind_code: '1', vi_prc: '3365', vi_dprt: '-10.03', vi_count: '1' },
      { hts_kor_isnm: '삼진엘앤디', mksc_shrn_iscd: '054090', vi_cls_code: 'Y', cntg_vi_hour: '140352', vi_cncl_hour: '000000', vi_kind_code: '1', vi_prc: '695', vi_dprt: '10.14', vi_count: '1' },
    ]);
    expect(v.map((x) => [x.code, x.active, x.gap])).toEqual([['054090', true, 10.14], ['321820', false, -10.03]]);
  });
  it('sumDaily adds the days inside each bar', () => {
    const day = (d: string) => Date.UTC(+d.slice(0, 4), +d.slice(4, 6) - 1, +d.slice(6, 8)) - 9 * 3600000;
    const bars = ['20261123', '20261130'].map((d) => ({ t: day(d), o: 1, h: 1, l: 1, c: 1, v: 1 }));
    const s = sumDaily(bars, [{ date: '20261124', amount: 10 }, { date: '20261127', amount: 5 }, { date: '20261130', amount: 7 }], 'amount');
    expect(s).toEqual([15, 7]);
    expect(restEndpoint('mktfunds')).toMatchObject({ trId: 'FHKST649100C0' });
    expect(restEndpoint('inquire_vi_status')).toMatchObject({ trId: 'FHPST01390000' });
  });
});

import { periodReturn } from '../src/shared/market';

describe('[2026-11-30] round 4: sector period returns', () => {
  it('change over n bars back, NaN when too short', () => {
    const c = [100, 101, 102, 103, 104, 105, 110];
    expect(periodReturn(c, 5)).toBeCloseTo((110 / 101 - 1) * 100, 6);
    expect(periodReturn(c, 6)).toBeCloseTo(10, 6);
    expect(Number.isNaN(periodReturn(c, 7))).toBe(true);
    expect(Number.isNaN(periodReturn([0, 5], 1))).toBe(true);
    expect(restEndpoint('exp_total_index')).toMatchObject({ trId: 'FHKUP11750000' });
  });
});

import { limitRuns, priceLimits } from '../src/shared/order';

describe('[2026-11-30] 상한가 / 하한가 runs', () => {
  it('limits: +/-30 % cut to the tick toward the base', () => {
    expect(priceLimits(18210)).toEqual({ up: 23650, down: 12750 }); // 466100 2026-11-27 closed at 23,650 (+29.87 %)
    expect(priceLimits(70300)).toEqual({ up: 91300, down: 49250 });
    expect(priceLimits(1000)).toEqual({ up: 1300, down: 700 });
    expect(priceLimits(0)).toBeNull();
  });
  it('runs of closes at the limit, split by a day change (new base)', () => {
    const c = [23000, 23650, 23650, 23650, 23500, 23650, 30700];
    const base = (i: number) => (i < 6 ? 18210 : 23650);
    expect(limitRuns(c, base)).toEqual([
      { from: 1, to: 3, up: true, price: 23650 },
      { from: 5, to: 5, up: true, price: 23650 },
      { from: 6, to: 6, up: true, price: 30700 },
    ]);
    expect(limitRuns([12750, 12800], () => 18210)).toEqual([{ from: 0, to: 0, up: false, price: 12750 }]);
    expect(limitRuns([100], () => null)).toEqual([]);
  });
});

import { limitsOf } from '../src/shared/order';

describe('[2026-11-30] index window limit rules', () => {
  it('futures +/-8 % on the 0.05 tick (2026-11-30 quote: 757.15 -> 817.70 / 696.60)', () => {
    expect(limitsOf('futures', 757.15)).toEqual({ up: 817.7, down: 696.6 });
  });
  it('ETF +/-30 % on the 5 won tick; index circuit breaker -8 % downward only', () => {
    expect(limitsOf('etf', 89800)).toEqual({ up: 116740, down: 62860 });
    expect(limitsOf('stock', 89800)).toEqual({ up: 116700, down: 62900 });
    expect(limitsOf('index', 2500)).toEqual({ down: 2300 });
    const closes = [2400, 2300, 2290, 2350, 2650];
    expect(limitRuns(closes, () => 2500, 'index')).toEqual([{ from: 1, to: 2, up: false, price: 2300 }]);
    expect(limitRuns([817.7, 817.65], () => 757.15, 'futures')).toEqual([{ from: 0, to: 0, up: true, price: 817.7 }]);
  });
});
