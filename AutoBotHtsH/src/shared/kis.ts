// Update log
// - [2026-12-18] type=feat owner=copilot (investor_trend_estimate (종목별 외인기관 추정가집계 HHPTJ04160200) and frgnmem_pchs_trend
//   (종목별 외국계 순매수추이 FHKST644400C0) allowed - the 차트+지수 window's intraday investor row)
// - [2026-12-15] type=fix (bookLadder: the 10-level ladder keeps the ask / bid boundary in the middle - levels missing in the
//   auction (KIS sends price 0) become empty rows at the far ends; the boundary moved up before (user 2026-12-15))
// - [2026-11-24] type=feat (Quote.vwap = 가중평균가: REST wghn_avrg_stck_prc, realtime WGHN_AVRG_STCK_PRC)
// - [2026-11-06] type=feat (KIS OpenAPI core for HtsH, pure functions (tests/kis.test.ts): server domains (real / paper), the inquiry-only
//   allowlist built from the generated spec (kisSpec.generated.ts) - only GET quotations/ranking TRs and the two realtime market-data TRs
//   are allowed, order / balance / account TRs are rejected by prefix as a second check -, realtime frame parsing ("0|H0STCNT0|003|a^b^..."),
//   the stock master file layout (kospi_code.mst / kosdaq_code.mst, same as stocks_info/kis_*_code_mst.py of the official repo), and the
//   normalizers that turn KIS responses into the app's quote / order book / trades / bars / ranking rows)
// - [2026-11-06] type=feat (inquire_time_itemconclusion (today's trades by time, 30 per call) allowed; toConclusionTrades(); trades carry
//   the accumulated volume (acml) as their identity, from REST acml_vol and realtime ACML_VOL)
// - [2026-11-12] type=feat (NXT: MasterItem.nxt + parseNxtCodes() for the public NXT master files, nxtOnlyHours() and a per-code
//   market code in multPriceParams() - the watchlist asks NXT prices (NX) for NXT symbols while KRX is closed)

import { KIS_SPEC } from './kisSpec.generated';
import type { Bar } from './price';
import { kstToEpoch } from './time';

export type KisEnv = 'real' | 'paper';

export const KIS_DOMAINS: Record<KisEnv, { rest: string; ws: string }> = {
  real: { rest: 'https://openapi.koreainvestment.com:9443', ws: 'ws://ops.koreainvestment.com:21000' },
  paper: { rest: 'https://openapivts.koreainvestment.com:29443', ws: 'ws://ops.koreainvestment.com:31000' },
};

/** REST calls per second the client allows itself (KIS limits are per app key; the bot may share it - stay well below) */
export const RATE_PER_SEC: Record<KisEnv, number> = { real: 8, paper: 2 };

// ---- inquiry-only allowlist ----

/** spec entries HtsH may call (REST) */
export const REST_APIS = [
  'inquire_price',
  'inquire_asking_price_exp_ccn',
  'inquire_ccnl',
  'inquire_time_itemconclusion',
  'inquire_time_itemchartprice',
  'inquire_time_dailychartprice',
  'inquire_daily_itemchartprice',
  'inquire_daily_price',
  'inquire_investor',
  'investor_trade_by_stock_daily',
  'search_stock_info',
  'intstock_multprice',
  'volume_rank',
  'fluctuation',
  'market_cap',
  'inquire_index_price',
  'inquire_daily_indexchartprice',
  'news_title',
  'chk_holiday',
  // [2026-11-26] overseas index minute chart (해외지수분봉조회) - the E-Mini Nasdaq 100 futures index of the index window
  'inquire_time_indexchartprice',
  // [2026-11-30] index window bar choice: domestic index minute bars (업종 분봉조회) and the futures index's day / week / month / year bars
  // (해외주식 종목/지수/환율기간별시세)
  'inquire_time_indexchartprice_kr',
  'inquire_daily_chartprice',
  'inquire_investor_daily_by_market',
  'comp_program_trade_daily',
  'comp_program_trade_today',
  'inquire_index_category_price',
  'inquire_index_daily_price',
  'near_new_highlow',
  'fo_inquire_price',
  'fo_time_chartprice',
  'fo_daily_chartprice',
  'mktfunds',
  'exp_total_index',
  'inquire_vi_status',
  // [2026-12-18] 차트+지수 intraday investor row: 외인·기관 추정가집계 / 외국계 순매수추이 of one stock
  'investor_trend_estimate',
  'frgnmem_pchs_trend',
] as const;
export type RestApi = (typeof REST_APIS)[number];

/** realtime TRs HtsH may subscribe to: KRX trades / order book, KRX + NXT combined trades / order book (no 체결통보 / account notices) */
export const WS_TRS = ['H0STCNT0', 'H0STASP0', 'H0UNCNT0', 'H0UNASP0'] as const;

/** renderer-facing TR -> combined (KRX + NXT) TR used for NXT-tradable symbols */
export const WS_COMBINED: Partial<Record<WsTr, WsTr>> = { H0STCNT0: 'H0UNCNT0', H0STASP0: 'H0UNASP0' };

/** combined-TR record -> the KRX record shape the renderer parses (tr renamed, 체결구분 CNTG_CLS_CODE -> CCLD_DVSN) */
export function toKrxRecord(tr: WsTr, rec: Record<string, string>): { tr: WsTr; rec: Record<string, string> } {
  if (tr === 'H0UNCNT0') return { tr: 'H0STCNT0', rec: { ...rec, CCLD_DVSN: rec.CCLD_DVSN ?? rec.CNTG_CLS_CODE ?? '' } };
  if (tr === 'H0UNASP0') return { tr: 'H0STASP0', rec };
  return { tr, rec };
}
export type WsTr = (typeof WS_TRS)[number];

/** tr_id prefixes of orders, balances and account services - never sent, whatever the allowlist says */
const FORBIDDEN_TR = /^(TTTC|VTTC|TTTS|VTTS|TTTK|VTTK|CTSC|CTRP|CTRGA|TTTO|VTTO|CTOS|JTCE|H0STCNI|H0IFCNI)/;
const ALLOWED_PATH = /^\/uapi\/domestic-stock\/v1\/(quotations|ranking)\/[a-z0-9-]+$/;
/** [2026-11-26] the one inquiry outside domestic-stock (open-trading-api examples_llm/overseas_stock/inquire_time_indexchartprice):
 *  its exact path and TR, not a pattern */
const EXTRA_SPEC: Record<string, { url: string; trIds: string[] }> = {
  inquire_time_indexchartprice: { url: '/uapi/overseas-price/v1/quotations/inquire-time-indexchartprice', trIds: ['FHKST03030200'] },
  // [2026-11-30] open-trading-api examples_llm/overseas_stock/inquire_daily_chartprice (the futures index's period bars)
  inquire_daily_chartprice: { url: '/uapi/overseas-price/v1/quotations/inquire-daily-chartprice', trIds: ['FHKST03030100'] },
  // [2026-11-30] examples_llm/domestic_stock/inquire_time_indexchartprice (업종 분봉조회 v1_국내주식-045): its name clashes with the
  // overseas one above, so it is listed here under its own name
  inquire_time_indexchartprice_kr: { url: '/uapi/domestic-stock/v1/quotations/inquire-time-indexchartprice', trIds: ['FHKUP03500200'] },
  // [2026-11-30] examples_llm/domestic_stock/inquire_investor_daily_by_market (시장별 투자자매매동향(일별) 국내주식-075)
  inquire_investor_daily_by_market: { url: '/uapi/domestic-stock/v1/quotations/inquire-investor-daily-by-market', trIds: ['FHPTJ04040000'] },
  // [2026-11-30] examples_llm/domestic_stock/comp_program_trade_daily / comp_program_trade_today (프로그램매매 종합현황 일별 / 시간)
  comp_program_trade_daily: { url: '/uapi/domestic-stock/v1/quotations/comp-program-trade-daily', trIds: ['FHPPG04600001'] },
  comp_program_trade_today: { url: '/uapi/domestic-stock/v1/quotations/comp-program-trade-today', trIds: ['FHPPG04600101'] },
  // [2026-11-30] examples_llm/domestic_stock/inquire_index_category_price (국내업종 구분별전체시세 v1_국내주식-066)
  inquire_index_category_price: { url: '/uapi/domestic-stock/v1/quotations/inquire-index-category-price', trIds: ['FHPUP02140000'] },
  // [2026-11-30] examples_llm/domestic_stock/inquire_index_daily_price (국내업종 일자별지수 v1_국내주식-065): the newest trading day + counts
  inquire_index_daily_price: { url: '/uapi/domestic-stock/v1/quotations/inquire-index-daily-price', trIds: ['FHPUP02120000'] },
  // [2026-11-30] examples_llm/domestic_stock/near_new_highlow (국내주식 신고_신저근접종목 상위 v1_국내주식-105)
  near_new_highlow: { url: '/uapi/domestic-stock/v1/ranking/near-new-highlow', trIds: ['FHPST01870000'] },
  // [2026-11-30] examples_llm/domestic_futureoption/{inquire_price, inquire_time_fuopchartprice, inquire_daily_fuopchartprice}: KOSPI200
  // futures quote / minute / period bars (quotations only; the futures order / balance TRs stay off the list)
  fo_inquire_price: { url: '/uapi/domestic-futureoption/v1/quotations/inquire-price', trIds: ['FHMIF10000000'] },
  fo_time_chartprice: { url: '/uapi/domestic-futureoption/v1/quotations/inquire-time-fuopchartprice', trIds: ['FHKIF03020200'] },
  fo_daily_chartprice: { url: '/uapi/domestic-futureoption/v1/quotations/inquire-daily-fuopchartprice', trIds: ['FHKIF03020100'] },
  // [2026-11-30] examples_llm/domestic_stock/{mktfunds, exp_total_index, inquire_vi_status}
  mktfunds: { url: '/uapi/domestic-stock/v1/quotations/mktfunds', trIds: ['FHKST649100C0'] },
  exp_total_index: { url: '/uapi/domestic-stock/v1/quotations/exp-total-index', trIds: ['FHKUP11750000'] },
  inquire_vi_status: { url: '/uapi/domestic-stock/v1/quotations/inquire-vi-status', trIds: ['FHPST01390000'] },
  // [2026-12-18] examples_llm/domestic_stock/investor_trend_estimate (종목별 외인기관 추정가집계 v1_국내주식-046) and
  // frgnmem_pchs_trend (종목별 외국계 순매수추이 국내주식-164)
  investor_trend_estimate: { url: '/uapi/domestic-stock/v1/quotations/investor-trend-estimate', trIds: ['HHPTJ04160200'] },
  frgnmem_pchs_trend: { url: '/uapi/domestic-stock/v1/quotations/frgnmem-pchs-trend', trIds: ['FHKST644400C0'] },
};
const EXTRA_PATHS = new Set(Object.values(EXTRA_SPEC).map((s) => s.url));

export interface RestEndpoint {
  api: RestApi;
  path: string;
  trId: string;
}

export function restEndpoint(api: string): RestEndpoint {
  if (!(REST_APIS as readonly string[]).includes(api)) throw new Error(`조회 전용: 허용되지 않은 API ${api}`);
  const spec = KIS_SPEC[api] ?? EXTRA_SPEC[api];
  if (!spec || !spec.url || !spec.trIds.length) throw new Error(`KIS 명세에 없는 API: ${api}`);
  const ep = { api: api as RestApi, path: spec.url, trId: spec.trIds[0] };
  assertInquiry(ep.path, ep.trId);
  return ep;
}

/** second line of defence: path and tr_id must look like a market-data inquiry */
export function assertInquiry(path: string, trId: string): void {
  if (FORBIDDEN_TR.test(trId)) throw new Error(`조회 전용: 주문/계좌 TR(${trId})은 사용할 수 없습니다`);
  if (!ALLOWED_PATH.test(path) && !EXTRA_PATHS.has(path)) throw new Error(`조회 전용: 시세 조회 경로가 아닙니다 (${path})`);
}

export function assertWsTr(trId: string): asserts trId is WsTr {
  if (FORBIDDEN_TR.test(trId) || !(WS_TRS as readonly string[]).includes(trId)) throw new Error(`조회 전용: 실시간 TR ${trId}는 구독할 수 없습니다`);
}

export const isCode = (c: string) => /^[0-9A-Z]{6}$/.test(c);

// ---- realtime frames ----

export interface WsFrame {
  encrypted: boolean;
  trId: string;
  count: number;
  /** one string[] per record (count records of `columns` fields each) */
  records: string[][];
}

/** "0|H0STCNT0|002|f1^f2^...^f1^f2^..." -> records; JSON control messages (PINGPONG, subscribe acks) -> null */
export function parseWsFrame(raw: string, columnsOf: (trId: string) => number): WsFrame | null {
  if (!raw || (raw[0] !== '0' && raw[0] !== '1')) return null;
  const parts = raw.split('|');
  if (parts.length < 4) return null;
  const [enc, trId, cnt] = parts;
  const data = parts.slice(3).join('|');
  const fields = data.split('^');
  const n = columnsOf(trId);
  const count = Math.max(1, parseInt(cnt, 10) || 1);
  const records: string[][] = [];
  if (n > 0) for (let i = 0; i + n <= fields.length && records.length < count; i += n) records.push(fields.slice(i, i + n));
  else records.push(fields);
  return { encrypted: enc === '1', trId, count, records };
}

export function wsColumns(trId: string): string[] {
  const spec = Object.values(KIS_SPEC).find((s) => s.trIds.includes(trId) && s.wsColumns.length);
  return spec ? spec.wsColumns : [];
}

export function recordToObject(trId: string, rec: string[]): Record<string, string> {
  const cols = wsColumns(trId);
  const o: Record<string, string> = {};
  cols.forEach((c, i) => (o[c] = rec[i] ?? ''));
  return o;
}

// ---- stock master (kospi_code.mst / kosdaq_code.mst) ----

export type Market = 'KOSPI' | 'KOSDAQ';

export interface MasterItem {
  code: string;
  name: string;
  market: Market;
  /** 그룹코드: ST 주권, EF ETF, EN ETN, RT 리츠, ... */
  group: string;
  std: string;
  /** also tradable on NXT (nxt_kospi_code.mst / nxt_kosdaq_code.mst) */
  nxt?: boolean;
}

/** NXT master file text (rows start with the 9-character short code like the KRX master) -> codes tradable on NXT */
export function parseNxtCodes(text: string): string[] {
  const out: string[] = [];
  for (const row of text.split('\n')) {
    const c = row.slice(0, 9).trim();
    if (isCode(c)) out.push(c);
  }
  return out;
}

/**
 * KST "HHMM": KRX is closed and only NXT can trade (pre-market 08:00 - 08:50, after-market 15:40 - 20:00). Outside NXT hours the
 * answer stays true so the last NXT price (after-market close) is shown until KRX opens at 09:00.
 */
export const nxtOnlyHours = (hm: string): boolean => hm < '0900' || hm >= '1540';

/** fixed tail width of each row (stocks_info/kis_kospi_code_mst.py: 228, kis_kosdaq_code_mst.py: 222) */
export const MASTER_TAIL: Record<Market, number> = { KOSPI: 228, KOSDAQ: 222 };

/** one decoded (cp949 -> string) row of the master file */
export function parseMasterRow(row: string, market: Market): MasterItem | null {
  const line = row.replace(/\r?\n$/, '');
  const tail = MASTER_TAIL[market];
  if (line.length <= tail + 21) return null;
  const head = line.slice(0, line.length - tail);
  const code = head.slice(0, 9).trim();
  const std = head.slice(9, 21).trim();
  const name = head.slice(21).trim();
  const group = line.slice(line.length - tail, line.length - tail + 2).trim();
  if (!code || !name) return null;
  return { code, name, market, group, std };
}

export const GROUP_LABEL: Record<string, string> = { ST: '주식', EF: 'ETF', EN: 'ETN', RT: '리츠', MF: '펀드', SC: '선박', IF: '인프라', DR: 'DR', SW: '워런트', SR: '신주인수권', BC: '수익증권', FE: '해외ETF', FS: '외국주' };

// ---- normalizers ----

export const num = (v: unknown): number => {
  if (v === null || v === undefined || v === '') return NaN;
  const n = Number(String(v).replace(/,/g, ''));
  return Number.isFinite(n) ? n : NaN;
};
const opt = (v: unknown) => {
  const n = num(v);
  return Number.isFinite(n) ? n : undefined;
};

/** KIS 1상한 2상승 3보합 4하한 5하락 -> signed change */
export const signed = (diff: unknown, sign: unknown): number => {
  const d = Math.abs(num(diff));
  if (!Number.isFinite(d)) return NaN;
  return sign === '4' || sign === '5' ? -d : d;
};

export interface Quote {
  code: string;
  price: number;
  change: number;
  changePct: number;
  sign: string;
  open?: number;
  high?: number;
  low?: number;
  prevClose?: number;
  upper?: number;
  lower?: number;
  volume?: number;
  amount?: number;
  volRatio?: number;
  /** [2026-11-24] 가중평균가 - the day's volume weighted average price (REST wghn_avrg_stck_prc, realtime WGHN_AVRG_STCK_PRC) */
  vwap?: number;
  per?: number;
  pbr?: number;
  eps?: number;
  bps?: number;
  marketCapEok?: number;
  listed?: number;
  foreignRate?: number;
  w52High?: number;
  w52HighDate?: string;
  w52Low?: number;
  w52LowDate?: string;
  yearHigh?: number;
  yearLow?: number;
  tickUnit?: number;
  market?: string;
  sector?: string;
  vi?: string;
  halted?: boolean;
  warn?: string;
  /** pivot points */
  pivot?: { r2?: number; r1?: number; p?: number; s1?: number; s2?: number };
  raw: Record<string, string>;
}

/** inquire_price output -> Quote */
export function toQuote(code: string, o: Record<string, string>): Quote {
  const prev = opt(o.stck_sdpr);
  return {
    code,
    price: num(o.stck_prpr),
    change: signed(o.prdy_vrss, o.prdy_vrss_sign),
    changePct: num(o.prdy_ctrt),
    sign: o.prdy_vrss_sign || '3',
    open: opt(o.stck_oprc),
    high: opt(o.stck_hgpr),
    low: opt(o.stck_lwpr),
    prevClose: prev,
    upper: opt(o.stck_mxpr),
    lower: opt(o.stck_llam),
    volume: opt(o.acml_vol),
    amount: opt(o.acml_tr_pbmn),
    volRatio: opt(o.prdy_vrss_vol_rate),
    vwap: opt(o.wghn_avrg_stck_prc),
    per: opt(o.per),
    pbr: opt(o.pbr),
    eps: opt(o.eps),
    bps: opt(o.bps),
    marketCapEok: opt(o.hts_avls),
    listed: opt(o.lstn_stcn),
    foreignRate: opt(o.hts_frgn_ehrt),
    w52High: opt(o.w52_hgpr),
    w52HighDate: o.w52_hgpr_date,
    w52Low: opt(o.w52_lwpr),
    w52LowDate: o.w52_lwpr_date,
    yearHigh: opt(o.stck_dryy_hgpr),
    yearLow: opt(o.stck_dryy_lwpr),
    tickUnit: opt(o.aspr_unit),
    market: o.rprs_mrkt_kor_name,
    sector: o.bstp_kor_isnm,
    vi: o.vi_cls_code && o.vi_cls_code !== 'N' ? o.vi_cls_code : undefined,
    halted: o.temp_stop_yn === 'Y',
    warn: [o.invt_caful_yn === 'Y' ? '투자유의' : '', o.short_over_yn === 'Y' ? '단기과열' : '', o.mang_issu_cls_code === 'Y' ? '관리종목' : '', o.sltr_yn === 'Y' ? '정리매매' : '']
      .filter(Boolean)
      .join(' '),
    pivot: { r2: opt(o.pvt_scnd_dmrs_prc), r1: opt(o.pvt_frst_dmrs_prc), p: opt(o.pvt_pont_val), s1: opt(o.pvt_frst_dmsp_prc), s2: opt(o.pvt_scnd_dmsp_prc) },
    raw: o,
  };
}

export interface OrderBook {
  time?: string;
  /** level 1..10, [price, qty, qtyChange] */
  asks: [number, number, number][];
  bids: [number, number, number][];
  totalAsk: number;
  totalBid: number;
  expected?: { price: number; volume: number; change: number };
}

/** inquire_asking_price_exp_ccn output1 (+ output2 for the expected price) */
export function toOrderBook(o1: Record<string, string>, o2?: Record<string, string>): OrderBook {
  const asks: [number, number, number][] = [];
  const bids: [number, number, number][] = [];
  for (let i = 1; i <= 10; i++) {
    const ap = num(o1[`askp${i}`]);
    const bp = num(o1[`bidp${i}`]);
    if (ap > 0) asks.push([ap, num(o1[`askp_rsqn${i}`]) || 0, num(o1[`askp_rsqn_icdc${i}`]) || 0]);
    if (bp > 0) bids.push([bp, num(o1[`bidp_rsqn${i}`]) || 0, num(o1[`bidp_rsqn_icdc${i}`]) || 0]);
  }
  const ex = o2 && num(o2.antc_cnpr) > 0 ? { price: num(o2.antc_cnpr), volume: num(o2.antc_vol) || 0, change: signed(o2.antc_cntg_vrss, o2.antc_cntg_vrss_sign) } : undefined;
  return { time: o1.aspr_acpt_hour, asks, bids, totalAsk: num(o1.total_askp_rsqn) || 0, totalBid: num(o1.total_bidp_rsqn) || 0, expected: ex };
}

export type BookLevel = [number, number, number];
/** [2026-12-15] (user) the order book ladder, top to bottom: n asks (highest first) over n bids. Levels missing in the auction
 *  (toOrderBook drops price 0) are null rows at the far ends - asks on top, bids at the bottom - so the ask / bid boundary stays in
 *  the middle */
export function bookLadder(ob: Pick<OrderBook, 'asks' | 'bids'>, n = 10): { asks: (BookLevel | null)[]; bids: (BookLevel | null)[] } {
  const a = ob.asks.slice(0, n).reverse();
  const b = ob.bids.slice(0, n);
  return { asks: [...Array<null>(n - a.length).fill(null), ...a], bids: [...b, ...Array<null>(n - b.length).fill(null)] };
}

/** realtime H0STASP0 record -> OrderBook */
export function wsToOrderBook(r: Record<string, string>): OrderBook {
  const lower: Record<string, string> = {};
  for (const [k, v] of Object.entries(r)) lower[k.toLowerCase()] = v;
  const ob = toOrderBook(lower);
  ob.time = r.BSOP_HOUR;
  ob.totalAsk = num(r.TOTAL_ASKP_RSQN) || 0;
  ob.totalBid = num(r.TOTAL_BIDP_RSQN) || 0;
  if (num(r.ANTC_CNPR) > 0) ob.expected = { price: num(r.ANTC_CNPR), volume: num(r.ANTC_VOL) || 0, change: signed(r.ANTC_CNTG_VRSS, r.ANTC_CNTG_VRSS_SIGN) };
  return ob;
}

export interface TradeTick {
  /** HHMMSS */
  time: string;
  price: number;
  change: number;
  volume: number;
  /** 1 buy, 5 sell, 0 unknown */
  side: number;
  strength?: number;
  /** came from a REST trade list (a realtime copy of it replaces it instead of being added) */
  rest?: boolean;
  /** accumulated volume after this trade - unique per trade within a day (REST acml_vol / realtime ACML_VOL) */
  acml?: number;
}

/**
 * inquire_time_itemconclusion output2 rows (newest first) -> trades. Side from the quote at the time: price at / above the ask = buy (1),
 * at / below the bid = sell (5).
 */
export function toConclusionTrades(rows: Record<string, string>[]): TradeTick[] {
  const out: TradeTick[] = [];
  for (const o of rows) {
    const price = num(o.stck_prpr);
    const acml = num(o.acml_vol);
    if (!(price > 0) || !o.stck_cntg_hour || !(acml > 0)) continue;
    const ask = num(o.askp);
    const bid = num(o.bidp);
    out.push({
      time: o.stck_cntg_hour,
      price,
      change: signed(o.prdy_vrss, o.prdy_vrss_sign),
      volume: num(o.cnqn) || 0,
      side: ask > 0 && price >= ask ? 1 : bid > 0 && price <= bid ? 5 : 0,
      strength: opt(o.tday_rltv),
      acml,
    });
  }
  return out;
}

/** inquire_ccnl output rows (newest first) */
export function toTrades(rows: Record<string, string>[]): TradeTick[] {
  return rows.map((o) => ({ time: o.stck_cntg_hour, price: num(o.stck_prpr), change: signed(o.prdy_vrss, o.prdy_vrss_sign), volume: num(o.cntg_vol) || 0, side: 0, strength: opt(o.tday_rltv) }));
}

/** realtime H0STCNT0 record -> trade + the quote fields it updates */
export function wsToTrade(r: Record<string, string>): { trade: TradeTick; quote: Partial<Quote> } {
  const change = signed(r.PRDY_VRSS, r.PRDY_VRSS_SIGN);
  const trade: TradeTick = { time: r.STCK_CNTG_HOUR, price: num(r.STCK_PRPR), change, volume: num(r.CNTG_VOL) || 0, side: r.CCLD_DVSN === '1' ? 1 : r.CCLD_DVSN === '5' ? 5 : 0, strength: opt(r.CTTR), acml: opt(r.ACML_VOL) };
  return {
    trade,
    quote: {
      price: trade.price,
      change,
      changePct: num(r.PRDY_CTRT),
      sign: r.PRDY_VRSS_SIGN,
      open: opt(r.STCK_OPRC),
      high: opt(r.STCK_HGPR),
      low: opt(r.STCK_LWPR),
      volume: opt(r.ACML_VOL),
      amount: opt(r.ACML_TR_PBMN),
      vwap: opt(r.WGHN_AVRG_STCK_PRC),
      halted: r.TRHT_YN === 'Y',
    },
  };
}

/** KIS date "YYYYMMDD" + time "HHMMSS" -> epoch ms (KST) */
export function kisTime(date: string, time = '000000'): number {
  const t = time.padStart(6, '0');
  return kstToEpoch(`${date.slice(0, 4)}-${date.slice(4, 6)}-${date.slice(6, 8)}`, `${t.slice(0, 2)}:${t.slice(2, 4)}:${t.slice(4, 6)}`);
}

/** minute chart rows (inquire_time_itemchartprice / inquire_time_dailychartprice output2) -> 1-minute bars, oldest first, no duplicates */
export function minuteRowsToBars(rows: Record<string, string>[]): Bar[] {
  const byT = new Map<number, Bar>();
  for (const o of rows) {
    const c = num(o.stck_prpr);
    if (!(c > 0) || !o.stck_bsop_date || !o.stck_cntg_hour) continue;
    // stck_cntg_hour is the START of the minute (102200 = 10:22:00-10:22:59; documented in the trading bot's r003, 2026-10-06)
    const t = kisTime(o.stck_bsop_date, o.stck_cntg_hour);
    byT.set(t, { t, o: num(o.stck_oprc) || c, h: num(o.stck_hgpr) || c, l: num(o.stck_lwpr) || c, c, v: num(o.cntg_vol) || 0 });
  }
  return [...byT.values()].sort((a, b) => a.t - b.t);
}

/** period chart rows (inquire_daily_itemchartprice / inquire_daily_indexchartprice output2) -> bars, oldest first.
 *  [2026-12-23] `withRef` (stock day rows): each bar carries r = its official previous close (기준가 = close - prdy_vrss). KIS
 *  answers prdy_vrss against the 기준가 also when the close is not the KRX one (UN rows: the last trade of the day, NXT / 시간외 included) */
export function dailyRowsToBars(rows: Record<string, string>[], withRef = false): Bar[] {
  const byT = new Map<number, Bar>();
  for (const o of rows) {
    const c = num(o.stck_clpr ?? o.bstp_nmix_prpr);
    if (!(c > 0) || !o.stck_bsop_date) continue;
    const t = kisTime(o.stck_bsop_date);
    const bar: Bar = {
      t,
      o: num(o.stck_oprc ?? o.bstp_nmix_oprc) || c,
      h: num(o.stck_hgpr ?? o.bstp_nmix_hgpr) || c,
      l: num(o.stck_lwpr ?? o.bstp_nmix_lwpr) || c,
      c,
      v: num(o.acml_vol) || 0,
    };
    if (withRef && o.prdy_vrss !== undefined && o.prdy_vrss !== '') {
      const r = c - signed(o.prdy_vrss, o.prdy_vrss_sign);
      if (r > 0 && Number.isFinite(r)) bar.r = r;
    }
    byT.set(t, bar);
  }
  return [...byT.values()].sort((a, b) => a.t - b.t);
}

/** [2026-12-23] (user 12-23: 종목 정보는 모든 창에서 같게 - 정규장 종가 기준) the KRX regular-session close from J minute rows
 *  (inquire_time_itemchartprice asked at 153000): the newest date's last bar starting by 15:30 (the closing-auction bar). After 15:30
 *  KIS's J price (현재가, multi price, the day's daily row) follows the 시간외 단일가 trades (16:00 - 18:00) - e.g. 073490 12-23:
 *  15:30 close 53,200, J price 54,100. null = no such bar. `auction` = the bar is the 15:30 one (a symbol without a closing-auction
 *  bar closes at its last trade - the last bar before; (Copilot 12-23) right after 15:30 the 15:30 bar may not be built yet, the
 *  caller then asks again) */
export function regularCloseOf(rows: Record<string, string>[]): { date: string; close: number; auction: boolean } | null {
  let best: Record<string, string> | null = null;
  for (const o of rows) {
    if (!o.stck_bsop_date || !o.stck_cntg_hour || o.stck_cntg_hour > '153000' || !(num(o.stck_prpr) > 0)) continue;
    if (!best || o.stck_bsop_date + o.stck_cntg_hour > best.stck_bsop_date + best.stck_cntg_hour) best = o;
  }
  return best ? { date: best.stck_bsop_date, close: num(best.stck_prpr), auction: best.stck_cntg_hour === '153000' } : null;
}

/** [2026-12-23] a price row (watch row / quote) with the regular close in place of its price; the change and rate against the row's
 *  own base (price - change = the 기준가), so they stay what the other windows show */
export function withRegularClose<T extends { price: number; change: number; changePct: number }>(row: T, close: number): T {
  if (!(close > 0) || row.price === close) return row;
  const base = row.price - row.change;
  if (!(base > 0)) return row;
  const change = close - base;
  return { ...row, price: close, change, changePct: Math.round((change / base) * 10000) / 100 };
}

/** [2026-12-23] a KRX (J) minute series cut at the closing auction: bars starting after 15:30 (시간외 종가 / 시간외 단일가 and KIS's
 *  empty fill bars, e.g. 15:31 - 15:59 at the expected price with 0 volume) are dropped - the last bar of a day is its regular close */
export function regularMinutes(bars: Bar[]): Bar[] {
  const cut = 15 * 3600000 + 30 * 60000;
  const kept = bars.filter((b) => (((b.t + 9 * 3600000) % 86400000) + 86400000) % 86400000 <= cut);
  return kept.length === bars.length ? bars : kept;
}

export interface RankRow {
  rank: number;
  code: string;
  name: string;
  price: number;
  change: number;
  changePct: number;
  volume: number;
  amount?: number;
  extra?: number;
}

/** volume_rank / fluctuation / market_cap rows */
export function toRankRows(rows: Record<string, string>[], extraField?: string): RankRow[] {
  return rows
    .map((o) => ({
      rank: num(o.data_rank),
      code: o.mksc_shrn_iscd || o.stck_shrn_iscd || '',
      name: o.hts_kor_isnm || '',
      price: num(o.stck_prpr),
      change: signed(o.prdy_vrss, o.prdy_vrss_sign),
      changePct: num(o.prdy_ctrt),
      volume: num(o.acml_vol) || 0,
      amount: opt(o.acml_tr_pbmn),
      extra: extraField ? opt(o[extraField]) : undefined,
    }))
    .filter((r) => r.code);
}

export interface WatchRow {
  code: string;
  name: string;
  market?: string;
  price: number;
  change: number;
  changePct: number;
  volume: number;
  open?: number;
  high?: number;
  low?: number;
  ask?: number;
  bid?: number;
  amount?: number;
  /** [2026-12-16] set only on an NXT row kept from an earlier call (the NX call failed): when that row was read (ms) */
  at?: number;
}

/** intstock_multprice rows */
export function toWatchRows(rows: Record<string, string>[]): WatchRow[] {
  return rows
    .map((o) => ({
      code: o.inter_shrn_iscd || '',
      name: o.inter_kor_isnm || '',
      market: o.kospi_kosdaq_cls_name,
      price: num(o.inter2_prpr),
      change: signed(o.inter2_prdy_vrss, o.prdy_vrss_sign),
      changePct: num(o.prdy_ctrt),
      volume: num(o.acml_vol) || 0,
      open: opt(o.inter2_oprc),
      high: opt(o.inter2_hgpr),
      low: opt(o.inter2_lwpr),
      ask: opt(o.inter2_askp),
      bid: opt(o.inter2_bidp),
      amount: opt(o.acml_tr_pbmn),
    }))
    .filter((r) => r.code);
}

/** [2026-12-20] an NX watch row with the integrated (UN) row's day totals - volume / amount / open / high / low as the daily chart
 *  (UN bars); price / change / ask / bid stay the NX ones (the latest NXT trade) */
export function withDayTotals(row: WatchRow, un: WatchRow): WatchRow {
  return {
    ...row,
    volume: un.volume,
    amount: un.amount ?? row.amount,
    open: un.open ?? row.open,
    high: un.high ?? row.high,
    low: un.low ?? row.low,
  };
}

/** multi-price params for up to 30 codes; `marketOf` = market code per code (J KRX, NX NXT - the TR takes one per symbol) */
export function multPriceParams(codes: string[], marketOf: (code: string) => string = () => 'J'): Record<string, string> {
  const p: Record<string, string> = {};
  codes.slice(0, 30).forEach((c, i) => {
    p[`FID_COND_MRKT_DIV_CODE_${i + 1}`] = marketOf(c);
    p[`FID_INPUT_ISCD_${i + 1}`] = c;
  });
  return p;
}

/** Korean label of a response field (from the official repo's COLUMN_MAPPING) */
export function fieldLabel(api: string, field: string): string {
  return KIS_SPEC[api]?.labels[field] || field;
}
