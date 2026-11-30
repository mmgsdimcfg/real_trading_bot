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
