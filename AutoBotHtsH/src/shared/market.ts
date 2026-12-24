// Update log
// - [2026-12-24] type=feat owner=claude (TicksCursor.w: range width of the parallel tick back-fill)
// - [2026-12-18] type=feat owner=copilot (MarketBackend.investorIntraday: the 차트+지수 window's intraday investor row)
// - [2026-11-06] type=feat (Market data contract between main and renderer: chart request/response, investor / daily / info / index / news
//   rows, and the MarketBackend interface implemented by the KIS backend (main/kisMarket.ts) and the demo backend (main/demoMarket.ts))
// - [2026-11-06] type=feat (ticks(): today's individual trades paged backwards - tick charts back-fill earlier trades)
// - [2026-11-20] type=feat (investorDaily(): about one year of daily investor net buying (shares) for the chart pane 투자자 누적)
// - [2026-11-30] type=feat (index charts of every kind: indexMinuteRowsToBars (domestic index minutes) / overseasPeriodRowsToBars (futures
//   index day..year bars); ChartReq.index also takes NQ_FUTURES.code)
// - [2026-11-30] type=feat (indexInvestor(): daily investor net buying of a domestic index's market (시장별 투자자매매동향(일별)), 억원,
//   today's row included while the market is open; marketInvestorRowsToDays)
// - [2026-11-30] type=feat (indexProgram() / indexProgramToday(): program trading net buying of an index's market (프로그램매매 종합현황
//   일별 / 시간), 억원 - 전체 / 비차익 / 차익; programDailyRowsToDays, programTodayRowsToMinutes)
// - [2026-11-30] type=feat (indexSectors(): the industry sectors of an index's market with their change (국내업종 구분별전체시세);
//   INDEX_SECTOR_QUERIES / sectorRowsOf)
// - [2026-11-30] type=feat (indexBreadth(): rising / falling stock counts of an index over time. KIS serves only the current counts
//   (no history), so the app records them: by minute for the session day and the last count of each day (noteBreadthSample))
// - [2026-11-30] type=feat (The same record also takes 신고가 / 신저가 counts (신고·신저 근접 순위, at most 30 a call -> capped) and the
//   market's running investor totals of the day (invP / invF / invO, 억원): noteBreadthSample merges any of these fields and a new minute
//   carries the fields of the minute before; highLowRowsOf; Breadth.highLow = the latest lists)
// - [2026-11-30] type=feat (Index window round 2: VKOSPI in INDEXES; KOSPI200 futures (K200F - the front quarterly contract,
//   k200FrontCode; KFutQuote with the basis; futuresRowsToBars) and USD/KRW (FX_USD, KIS 해외 기간별시세 market X, no minute bars))
// - [2026-11-30] type=feat (Round 3: marketFunds() 증시자금 (고객예탁금 / 신용융자 / 미수금, 억원), indexAmounts() daily traded amount,
//   expIndex() 예상지수 before the open / close, viList() VI 발동 종목 - parsers fundsRowsOf / viRowsOf / toExpIndex)
// - [2026-11-30] type=feat (Round 4: sectorReturns() - each sector's 1-week / 1-month change from its daily closes (periodReturns))

import type { Flows, IntraFlow } from './chartContext';
import type { Bar, ChartKind } from './price';
import type { OrderBook, Quote, RankRow, TradeTick, WatchRow } from './kis';

export interface ChartReq {
  code: string;
  kind: ChartKind;
  /** ticks per bar (tick) / minutes per bar (min) */
  n: number;
  /** minute charts: trading days to load (1 = today; more needs a real account - KIS keeps up to 1 year of minutes) */
  days?: number;
  /** index chart (KOSPI 0001, KOSDAQ 1001, KOSPI200 2001; [2026-11-30] NQ_FUTURES.code = the overseas futures index) - every kind
   *  except tick */
  index?: boolean;
  /** refresh only the newest page and merge (live update) */
  refresh?: boolean;
}

/** today's individual trades, newest first, paged backwards (inquire_time_itemconclusion) */
export interface TicksReq {
  code: string;
  /** continue below this point (from a previous TicksRes.next); none = from now */
  cursor?: TicksCursor;
  /** calls to make (30 trades each), 1 - 20 */
  pages?: number;
  /** stop once a trade with acml <= until was reached (catching up to trades already held) */
  until?: number;
}
export interface TicksCursor {
  /** HHMMSS to ask from */
  hour: string;
  /** accumulated volume of the oldest trade received */
  acml: number;
  /** [2026-12-24] range width (seconds) the parallel back-fill used - the next call starts with it */
  w?: number;
}
export interface TicksRes {
  trades: TradeTick[];
  /** where to continue; null = reached the start of the day */
  next: TicksCursor | null;
  /** seconds with more than 30 trades - the rest of such a second cannot be fetched and was skipped */
  skipped: number;
}

export interface ChartRes {
  bars: Bar[];
  note?: string;
  name?: string;
  /** [2026-11-19] served from the cache and older than its reuse window - the window asks for a refresh right away */
  stale?: boolean;
  /** [2026-12-15] (Codex 76) a failed refresh answered with the cached bars: a window keeps what it shows (and its fetch time - the
   *  realtime trades since then stay rolled in), only the note is new */
  cached?: boolean;
}

export interface DailyRow {
  date: string;
  open: number;
  high: number;
  low: number;
  close: number;
  change: number;
  changePct: number;
  volume: number;
  foreignNet?: number;
  foreignRate?: number;
}

export interface InvestorRow extends Flows {
  date: string;
  close: number;
  change: number;
  person: number;
  foreign: number;
  institution: number;
  /** net buy amount, million KRW */
  personAmt?: number;
  foreignAmt?: number;
  institutionAmt?: number;
}

/** [2026-11-20] one trading day of investor net buying (investor_trade_by_stock_daily), shares */
export interface InvestorDay extends Flows {
  date: string;
  person: number;
  foreign: number;
  institution: number;
  /** [2026-11-23] close, change vs the previous close and net buy amounts (million KRW) - the stock info window's table */
  close?: number;
  change?: number;
  personAmt?: number;
  foreignAmt?: number;
  institutionAmt?: number;
}

export interface InfoField {
  label: string;
  value: string;
}

export interface IndexQuote {
  code: string;
  name: string;
  value: number;
  change: number;
  changePct: number;
  sign: string;
  volume?: number;
  amount?: number;
  open?: number;
  high?: number;
  low?: number;
  up?: number;
  upLimit?: number;
  flat?: number;
  down?: number;
  downLimit?: number;
}

export interface NewsRow {
  date: string;
  time: string;
  title: string;
  source: string;
  codes: string[];
}

export type RankType = 'volume' | 'amount' | 'rise' | 'fall' | 'cap';
export interface RankReq {
  type: RankType;
  /** 0000 all, 0001 KOSPI, 1001 KOSDAQ */
  market: '0000' | '0001' | '1001';
}

export interface MarketBackend {
  /** [2026-11-23] 'guest' = through another AutoBotHtsH that is logged in to KIS (main/guest.ts) */
  readonly kind: 'kis' | 'demo' | 'guest';
  quote(code: string): Promise<Quote>;
  orderbook(code: string): Promise<OrderBook>;
  trades(code: string): Promise<TradeTick[]>;
  chart(req: ChartReq): Promise<ChartRes>;
  ticks(req: TicksReq): Promise<TicksRes>;
  daily(code: string): Promise<DailyRow[]>;
  investor(code: string): Promise<InvestorRow[]>;
  /** [2026-11-20] about one year of daily investor net buying, oldest first (chart pane 투자자 누적) */
  investorDaily(code: string): Promise<InvestorDay[]>;
  /** [2026-12-18] the newest trading day's running net buying of one stock by time: 외국계 순매수추이 + 외인·기관 추정가집계 */
  investorIntraday(code: string): Promise<IntraFlow[]>;
  /** [2026-11-30] a domestic index's (INDEXES) market: about 300 days of investor net buying, oldest first, person / foreign /
   *  institution in 억원 (today's running total included during the session) - the index window's 투자자 누적 pane */
  indexInvestor(code: string): Promise<InvestorDay[]>;
  /** [2026-11-30] a domestic index's market: about one year of daily program trading net buying (억원), oldest first, today included */
  indexProgram(code: string): Promise<ProgramDay[]>;
  /** [2026-11-30] today's (the newest trading day's) running program net buying by minute, oldest first. KIS serves only the last 30
   *  minutes, so the earlier minutes are the ones the app collected while it asked (kept on disk for the day) */
  indexProgramToday(code: string): Promise<ProgramMinute[]>;
  /** [2026-11-30] the industry sectors of a domestic index (INDEXES) with value / change, in sector code order */
  indexSectors(code: string): Promise<SectorRow[]>;
  /** [2026-11-30] rising / falling stock counts of a domestic index as recorded by this app: the session day by minute and the days
   *  recorded before (KIS keeps no history of them) */
  indexBreadth(code: string): Promise<Breadth>;
  /** [2026-11-30] KOSPI200 futures, the front quarterly contract: quote, basis, open interest */
  k200Futures(): Promise<KFutQuote>;
  /** [2026-11-30] USD/KRW (KIS 해외 기간별시세, market X) */
  fxQuote(): Promise<IndexQuote>;
  /** [2026-11-30] 증시자금 종합: about 300 days, oldest first, 억원 (KIS publishes it a few business days late) */
  marketFunds(): Promise<FundsDay[]>;
  /** [2026-11-30] a domestic index's daily traded amount, about 300 days, oldest first, 억원 (today's running total included) */
  indexAmounts(code: string): Promise<AmountDay[]>;
  /** [2026-11-30] expected index of the pre-open / closing auction (null outside 08:30 - 09:00 / 15:20 - 15:30 or without a value) */
  expIndex(code: string): Promise<ExpIndex | null>;
  /** [2026-11-30] today's VI (volatility interruption) stocks of the index's market, newest first */
  viList(code: string): Promise<ViList>;
  /** [2026-11-30] the sectors of a domestic index with their 1-week (5 trading days) / 1-month (20) change % */
  sectorReturns(code: string): Promise<SectorReturn[]>;
  info(code: string): Promise<InfoField[]>;
  multi(codes: string[]): Promise<WatchRow[]>;
  rank(req: RankReq): Promise<RankRow[]>;
  index(code: string): Promise<IndexQuote>;
  /** [2026-11-26] E-Mini Nasdaq 100 futures index (KIS 해외지수, delayed about 10 minutes): quote + today's 1-minute bars */
  nqFutures(): Promise<NqFutures>;
  news(code: string): Promise<NewsRow[]>;
}

export const INDEXES: { code: string; name: string }[] = [
  { code: '0001', name: 'KOSPI' },
  { code: '1001', name: 'KOSDAQ' },
  { code: '2001', name: 'KOSPI200' },
  // [2026-11-30] volatility index (업종 코드 0503): no investor / program / sector / breadth data
  { code: '0503', name: 'VKOSPI' },
];

/** [2026-11-30] 증시자금 one day, 억원 */
export interface FundsDay {
  date: string;
  /** 고객예탁금 */
  deposit: number;
  /** 신용융자 잔고 */
  credit: number;
  /** 미수금 */
  unpaid: number;
  /** 선물 예수금 */
  futDeposit: number;
}
/** [2026-11-30] 국내 증시자금 종합 (FHKST649100C0) output -> days, oldest first (values are 억원 already) */
export function fundsRowsOf(rows: Record<string, string>[]): FundsDay[] {
  const byD = new Map<string, FundsDay>();
  for (const r of rows) {
    const d = String(r.bsop_date || '');
    if (!/^\d{8}$/.test(d)) continue;
    byD.set(d, { date: d, deposit: fnum(r.cust_dpmn_amt), credit: fnum(r.crdt_loan_rmnd), unpaid: fnum(r.uncl_amt), futDeposit: fnum(r.futs_tfam_amt) });
  }
  return [...byD.values()].sort((a, b) => (a.date < b.date ? -1 : 1));
}
export interface AmountDay {
  date: string;
  /** 억원 */
  amount: number;
}
/** [2026-11-30] the expected index of an auction (예상체결) */
export interface ExpIndex {
  phase: 'open' | 'close';
  value: number;
  change: number;
  changePct: number;
  up: number;
  down: number;
  flat: number;
}
/** [2026-11-30] 예상체결 전체지수 (FHKUP11750000) output1 -> ExpIndex (null without a value) */
export function toExpIndex(o: Record<string, string>, phase: 'open' | 'close'): ExpIndex | null {
  const v = fnum(o.bstp_nmix_prpr);
  if (!(v > 0)) return null;
  const sgn = String(o.prdy_vrss_sign || '');
  const neg = sgn === '4' || sgn === '5';
  return { phase, value: v, change: (neg ? -1 : 1) * Math.abs(fnum(o.bstp_nmix_prdy_vrss)), changePct: (neg ? -1 : 1) * Math.abs(fnum(o.prdy_ctrt)), up: fnum(o.ascn_issu_cnt), down: fnum(o.down_issu_cnt), flat: fnum(o.stnr_issu_cnt) };
}
/** [2026-11-30] the auction an expected index belongs to at a KST time HHMM ('' = none) */
export function expPhase(hm: string): 'open' | 'close' | '' {
  return hm >= '0830' && hm < '0900' ? 'open' : hm >= '1520' && hm < '1530' ? 'close' : '';
}
export interface SectorReturn {
  code: string;
  /** % change over 5 / 20 trading days (NaN when the bars are too few) */
  w1: number;
  m1: number;
}
/** [2026-11-30] % change of the newest close over `back` bars (closes oldest first); NaN when too short */
export function periodReturn(closes: number[], back: number): number {
  const n = closes.length;
  if (n <= back || !(closes[n - 1 - back] > 0)) return NaN;
  return (closes[n - 1] / closes[n - 1 - back] - 1) * 100;
}

export interface ViRow {
  code: string;
  name: string;
  /** HHMMSS of the trigger / release ('000000' while still on) */
  at: string;
  until: string;
  active: boolean;
  /** 1 정적, 2 동적, 3 정적 + 동적 */
  kind: string;
  price: number;
  /** % from the reference price */
  gap: number;
  count: number;
}
export interface ViList {
  rows: ViRow[];
  /** the list is full (KIS returns at most this many) */
  capped: boolean;
}
export const VI_CAP = 30;
/** [2026-11-30] VI 현황 (FHPST01390000) output -> rows, newest trigger first */
export function viRowsOf(rows: Record<string, string>[]): ViRow[] {
  const out: ViRow[] = [];
  for (const r of rows) {
    const code = String(r.mksc_shrn_iscd || '');
    if (!/^[0-9A-Z]{6}$/.test(code)) continue;
    out.push({
      code,
      name: String(r.hts_kor_isnm || code).trim(),
      at: String(r.cntg_vi_hour || ''),
      until: String(r.vi_cncl_hour || ''),
      active: r.vi_cls_code === 'Y',
      kind: String(r.vi_kind_code || ''),
      price: fnum(r.vi_prc),
      gap: fnum(r.vi_dprt) || fnum(r.vi_dmc_dprt),
      count: fnum(r.vi_count),
    });
  }
  return out.sort((a, b) => (a.at < b.at ? 1 : a.at > b.at ? -1 : 0));
}

/** [2026-11-30] the index window's KOSPI200 futures card (the chart code; the backend asks the front contract) */
export const K200F = { code: 'K200F', name: '코스피200 선물' } as const;
/** [2026-11-30] the index window's USD/KRW card: KIS 해외 기간별시세 code FX@KRW in market X (measured 2026-11-30: day / week / month
 *  rows; the overseas minute TR answers nothing for it) */
export const FX_USD = { code: 'FX@KRW', market: 'X', name: '원/달러' } as const;

/** [2026-11-30] KOSPI200 futures quote (지수선물 시세 FHMIF10000000) */
export interface KFutQuote {
  /** the contract asked, e.g. A01612 */
  code: string;
  name: string;
  value: number;
  change: number;
  changePct: number;
  sign: string;
  prevClose: number;
  /** 시장 베이시스 (futures - KOSPI200) and 이론 베이시스 */
  basis: number;
  theoBasis: number;
  /** 괴리율 % (futures vs theoretical price) */
  gap: number;
  spot: number;
  openInt: number;
  openIntChg: number;
  /** YYYYMMDD */
  lastTradeDate: string;
  daysLeft: number;
}

/** [2026-11-30] the front quarterly KOSPI200 futures contract on a day: code A01 + year's last digit + month (fo_idx_code_mts.mst, 2026-11-30:
 *  A01612 = 2026-12). It expires on the second Thursday of March / June / September / December; from the day after, the next one */
export function k200FrontCode(now: number): { code: string; expiry: string } {
  const k = new Date(now + 9 * 3600000);
  const today = k.toISOString().slice(0, 10).replace(/-/g, '');
  let y = k.getUTCFullYear();
  let m = Math.ceil((k.getUTCMonth() + 1) / 3) * 3;
  const second = (yy: number, mm: number) => {
    const d0 = new Date(Date.UTC(yy, mm - 1, 1)).getUTCDay();
    return 1 + ((4 - d0 + 7) % 7) + 7;
  };
  for (let i = 0; i < 2; i++) {
    const expiry = `${y}${String(m).padStart(2, '0')}${String(second(y, m)).padStart(2, '0')}`;
    if (today <= expiry) return { code: `A01${y % 10}${String(m).padStart(2, '0')}`, expiry };
    m += 3;
    if (m > 12) (m -= 12), y++;
  }
  return { code: `A01${y % 10}${String(m).padStart(2, '0')}`, expiry: '' };
}

/** [2026-11-30] 지수선물 시세 output1 (+ output3 = KOSPI200) -> KFutQuote */
export function toKFutQuote(code: string, o: Record<string, string>, spot: Record<string, string>, today: string): KFutQuote {
  const sgn = String(o.prdy_vrss_sign || '');
  const neg = sgn === '4' || sgn === '5';
  const diff = Math.abs(fnum(o.futs_prdy_vrss));
  const last = String(o.futs_last_tr_date || '');
  const days = /^\d{8}$/.test(last) && /^\d{8}$/.test(today) ? Math.round((kstAt(last) - kstAt(today)) / 86400000) : 0;
  return {
    code,
    name: String(o.hts_kor_isnm || code).trim(),
    value: fnum(o.futs_prpr),
    change: neg ? -diff : diff,
    changePct: neg ? -Math.abs(fnum(o.futs_prdy_ctrt)) : Math.abs(fnum(o.futs_prdy_ctrt)),
    sign: sgn,
    prevClose: fnum(o.futs_prdy_clpr),
    basis: fnum(o.mrkt_basis),
    theoBasis: fnum(o.basis),
    gap: fnum(o.dprt),
    spot: fnum(spot.bstp_nmix_prpr),
    openInt: fnum(o.hts_otst_stpl_qty),
    openIntChg: fnum(o.otst_stpl_qty_icdc),
    lastTradeDate: last,
    daysLeft: days,
  };
}

/** [2026-11-30] 선물옵션 분봉 (FHKIF03020200, stck_cntg_hour = bar start like the index minutes) / 기간별 (FHKIF03020100) rows -> bars */
export function futuresRowsToBars(rows: Record<string, string>[]): Bar[] {
  const byT = new Map<number, Bar>();
  for (const r of rows) {
    const d = String(r.stck_bsop_date || '');
    const hRaw = String(r.stck_cntg_hour || '');
    const c = fnum(r.futs_prpr);
    if (!/^\d{8}$/.test(d) || !(c > 0)) continue;
    if (hRaw && !/^([01]\d|2[0-3])[0-5]\d[0-5]\d$/.test(hRaw.padStart(6, '0'))) continue;
    const t = hRaw ? kstAt(d, hRaw.padStart(6, '0')) : kstAt(d);
    byT.set(t, { t, o: fnum(r.futs_oprc) || c, h: fnum(r.futs_hgpr) || c, l: fnum(r.futs_lwpr) || c, c, v: fnum(hRaw ? r.cntg_vol : r.acml_vol) });
  }
  return [...byT.values()].sort((a, b) => a.t - b.t);
}

/** [2026-11-26] The index window's Nasdaq-100 card (user 2026-11-26: E-mini Nasdaq 100 futures as a reference). The KIS CME futures feed
 *  is refused for the account (EGW00550, paid subscription), so the card shows this KRX-listed ETF: during the regular session its
 *  5-minute returns move with the futures (correlation about 0.9, FX included). Display only - no trading decision or alert reads it
 *  (AutoBot/nq_futures_indicator_plan_20261126.md). */
export const NQ_PROXY = { code: '133690', name: '나스닥100 (ETF)', full: 'TIGER 미국나스닥100' } as const;

/** [2026-11-26] E-Mini Nasdaq 100 futures as KIS serves it in 해외지수 (mobile app: 투자정보 > 지수/환율/금리 > 해외지수; code of
 *  frgn_code.mst 'FENXH' -> ENXH, market N). Measured 2026-11-26: the newest 1-minute bar is about 10 minutes behind the clock. */
export const NQ_FUTURES = { code: 'ENXH', market: 'N', name: '나스닥100 선물', full: 'E-Mini Nasdaq 100 지수선물' } as const;

export interface NqFutures {
  name: string;
  value: number;
  change: number;
  changePct: number;
  sign: string;
  prevClose?: number;
  /** 1-minute bars, oldest first (KST) */
  bars: Bar[];
  /** start of the newest bar (epoch ms), null without bars */
  lastBarAt: number | null;
}

const fnum = (v: unknown): number => {
  const n = Number(String(v ?? '').replace(/,/g, ''));
  return Number.isFinite(n) ? n : 0;
};

/** 해외지수분봉조회 output1 / output2 -> NqFutures (rows: stck_bsop_date YYYYMMDD, stck_cntg_hour HHMMSS in KST, optn_* prices) */
export function toNqFutures(o1: Record<string, string>, rows: Record<string, string>[]): NqFutures {
  const bars: Bar[] = [];
  for (const r of rows) {
    const d = String(r.stck_bsop_date || '');
    const h = String(r.stck_cntg_hour || '').padStart(6, '0');
    const c = fnum(r.optn_prpr);
    if (!/^\d{8}$/.test(d) || !/^\d{6}$/.test(h) || !(c > 0)) continue;
    const t = Date.UTC(+d.slice(0, 4), +d.slice(4, 6) - 1, +d.slice(6, 8), +h.slice(0, 2), +h.slice(2, 4), 0) - 9 * 3600_000;
    bars.push({ t, o: fnum(r.optn_oprc) || c, h: fnum(r.optn_hgpr) || c, l: fnum(r.optn_lwpr) || c, c, v: fnum(r.cntg_vol) });
  }
  bars.sort((a, b) => a.t - b.t);
  const value = fnum(o1.ovrs_nmix_prpr);
  const sign = String(o1.prdy_vrss_sign || '3');
  const abs = Math.abs(fnum(o1.ovrs_nmix_prdy_vrss));
  const down = sign === '4' || sign === '5';
  return {
    name: String(o1.hts_kor_isnm || NQ_FUTURES.full).trim(),
    value,
    change: down ? -abs : abs,
    changePct: (down ? -1 : 1) * Math.abs(fnum(o1.prdy_ctrt)),
    sign,
    prevClose: fnum(o1.ovrs_nmix_prdy_clpr) || undefined,
    bars,
    lastBarAt: bars.length ? bars[bars.length - 1].t : null,
  };
}

const kstAt = (d: string, h = '000000'): number =>
  Date.UTC(+d.slice(0, 4), +d.slice(4, 6) - 1, +d.slice(6, 8), +h.slice(0, 2), +h.slice(2, 4), +h.slice(4, 6)) - 9 * 3600_000;

/** [2026-11-30] 업종 분봉조회 (FHKUP03500200) output2 -> bars, oldest first. stck_cntg_hour is the bar START for every interval
 *  (measured 2026-11-30 10:33: the 300 s rows read 103000, 102500, ...); the day's summary rows 888888 / 999999 are not bars. */
export function indexMinuteRowsToBars(rows: Record<string, string>[]): Bar[] {
  const byT = new Map<number, Bar>();
  for (const r of rows) {
    const d = String(r.stck_bsop_date || '');
    const h = String(r.stck_cntg_hour || '').padStart(6, '0');
    const c = fnum(r.bstp_nmix_prpr);
    if (!/^\d{8}$/.test(d) || !/^([01]\d|2[0-3])[0-5]\d[0-5]\d$/.test(h) || !(c > 0)) continue;
    const t = kstAt(d, h);
    byT.set(t, { t, o: fnum(r.bstp_nmix_oprc) || c, h: fnum(r.bstp_nmix_hgpr) || c, l: fnum(r.bstp_nmix_lwpr) || c, c, v: fnum(r.cntg_vol) });
  }
  return [...byT.values()].sort((a, b) => a.t - b.t);
}

/** [2026-11-30] 해외 기간별시세 (FHKST03030100) output2 -> bars, oldest first (a month / year row is dated in its period) */
export function overseasPeriodRowsToBars(rows: Record<string, string>[]): Bar[] {
  const byT = new Map<number, Bar>();
  for (const r of rows) {
    const d = String(r.stck_bsop_date || '');
    const c = fnum(r.ovrs_nmix_prpr);
    if (!/^\d{8}$/.test(d) || !(c > 0)) continue;
    const t = kstAt(d);
    byT.set(t, { t, o: fnum(r.ovrs_nmix_oprc) || c, h: fnum(r.ovrs_nmix_hgpr) || c, l: fnum(r.ovrs_nmix_lwpr) || c, c, v: fnum(r.acml_vol) });
  }
  return [...byT.values()].sort((a, b) => a.t - b.t);
}

/** [2026-11-30] rising / falling / unchanged stock counts of an index (상한 / 하한 included in up / down) */
export interface BreadthCount {
  up: number;
  down: number;
  flat: number;
  upLimit: number;
  downLimit: number;
}
/** [2026-11-30] the other fields one record can hold: 신고가 / 신저가 counts (a count of HIGHLOW_CAP means "that many or more") and the
 *  market's investor net buying of the day so far (개인 / 외국인 / 기관, 억원) */
export interface MarketExtra {
  newHigh?: number;
  newLow?: number;
  invP?: number;
  invF?: number;
  invO?: number;
}
export type MarketSample = Partial<BreadthCount> & MarketExtra;
/** the 신고·신저 근접 ranking returns at most this many stocks */
export const HIGHLOW_CAP = 30;
export interface HighLowStock {
  code: string;
  name: string;
  price: number;
  changePct: number;
}
export interface HighLow {
  highs: HighLowStock[];
  lows: HighLowStock[];
  /** epoch ms of the answer */
  at: number;
}
/** [2026-11-30] 신고·신저 근접 순위 (FHPST01870000, 괴리율 0 - 0, 거래량 1주 이상) output -> the stocks AT the new high / low. Measured
 *  2026-11-30: without the volume filter stocks without a trade today (price = high = low) are listed too */
export function highLowRowsOf(rows: Record<string, string>[], low: boolean): HighLowStock[] {
  const out: HighLowStock[] = [];
  for (const r of rows) {
    const code = String(r.mksc_shrn_iscd || '');
    const rate = fnum(low ? r.lwpr_near_rate : r.hprc_near_rate);
    if (!/^[0-9A-Z]{6}$/.test(code) || !(fnum(r.acml_vol) > 0) || Math.abs(rate) > 0.005) continue;
    const sgn = String(r.prdy_vrss_sign || '');
    const pct = Math.abs(fnum(r.prdy_ctrt));
    out.push({ code, name: String(r.hts_kor_isnm || code).trim(), price: fnum(r.stck_prpr), changePct: sgn === '4' || sgn === '5' ? -pct : pct });
  }
  return out;
}
export interface BreadthMinute extends Partial<BreadthCount>, MarketExtra {
  /** epoch ms of the minute */
  t: number;
  hm: string;
}
export interface BreadthDay extends Partial<BreadthCount>, MarketExtra {
  date: string;
}
export interface Breadth {
  /** the session day the minutes belong to ('' before the first sample) */
  date: string;
  minutes: BreadthMinute[];
  /** oldest first, one per recorded trading day (its last count) */
  days: BreadthDay[];
  /** [2026-11-30] the latest 신고가 / 신저가 lists (not kept on disk) */
  highLow?: HighLow;
}
/** days of breadth history kept */
export const BREADTH_DAYS = 400;

/**
 * [2026-11-30] records one count sample into `st` (changed in place). `tradeDate` = the newest trading day KIS reports (지수 일자별), so a
 * holiday / weekend answer (the last session's frozen counts) is not taken for today. Minutes 09:00 - 15:35 KST; the day's count until
 * 18:00 (the closing count after the session). Returns false when nothing was recorded.
 */
export function noteBreadthSample(st: Breadth, now: number, c: MarketSample, tradeDate: string): boolean {
  const k = new Date(now + 9 * 3600000).toISOString();
  const today = k.slice(0, 10).replace(/-/g, '');
  const hm = k.slice(11, 16).replace(':', '');
  if (tradeDate !== today || hm < '0900' || hm > '1800') return false;
  const cnt: MarketSample = {};
  if (c.up !== undefined || c.down !== undefined || c.flat !== undefined) {
    const up = c.up || 0;
    const down = c.down || 0;
    const flat = c.flat || 0;
    if (!(up + down + flat > 0)) return false;
    Object.assign(cnt, { up, down, flat, upLimit: c.upLimit || 0, downLimit: c.downLimit || 0 });
  }
  for (const f of ['newHigh', 'newLow', 'invP', 'invF', 'invO'] as const) if (typeof c[f] === 'number' && Number.isFinite(c[f])) cnt[f] = c[f];
  if (!Object.keys(cnt).length) return false;
  if (st.date !== today) (st.date = today), (st.minutes = []);
  if (hm <= '1535') {
    const t = Math.floor(now / 60000) * 60000;
    const last = st.minutes[st.minutes.length - 1];
    if (last && last.t === t) Object.assign(last, cnt);
    // a new minute carries the fields of the minute before (each field comes at its own pace)
    else if (!last || last.t < t) st.minutes.push({ ...(last ? { ...last } : {}), ...cnt, t, hm });
  }
  const d = st.days[st.days.length - 1];
  if (d && d.date === today) Object.assign(d, cnt);
  else {
    st.days = st.days.filter((x) => x.date !== today);
    st.days.push({ ...cnt, date: today });
    st.days.sort((a, b) => (a.date < b.date ? -1 : 1));
    if (st.days.length > BREADTH_DAYS) st.days = st.days.slice(-BREADTH_DAYS);
  }
  return true;
}

/** [2026-11-30] one industry sector index (업종) */
export interface SectorRow {
  code: string;
  name: string;
  value: number;
  change: number;
  changePct: number;
  /** traded amount, million KRW */
  amount: number;
}
/** [2026-11-30] 국내업종 구분별전체시세 (FHPUP02140000) calls per index card and the sector codes kept from them. Measured 2026-11-30:
 *  KOSPI K/0 lists 종합, size groups, the 0005 - 0030 industries and other indexes; KOSDAQ Q/0 is a mixed list of unrelated indexes,
 *  Q/3 (일반구분) gives the 1006 - 1031 industries and Q/1 adds 1015 오락·문화 (and 소속부 groups, dropped); KOSPI200 K2/0 has the
 *  K-sectors 2009 - 2018 and 2039 among leveraged / TR variants */
export const INDEX_SECTOR_QUERIES: Record<string, { mk: 'K' | 'Q' | 'K2'; blng: string }[]> = {
  '0001': [{ mk: 'K', blng: '0' }],
  '1001': [
    { mk: 'Q', blng: '3' },
    { mk: 'Q', blng: '1' },
  ],
  '2001': [{ mk: 'K2', blng: '0' }],
};
const SECTOR_KEEP: Record<string, (n: number) => boolean> = {
  '0001': (n) => n >= 5 && n <= 30,
  '1001': (n) => n >= 1005 && n <= 1031,
  '2001': (n) => (n >= 2009 && n <= 2018) || n === 2039,
};
/** [2026-11-30] output2 rows of the calls above -> the industry sectors of `index`, code order, one row per code */
export function sectorRowsOf(index: string, rows: Record<string, string>[]): SectorRow[] {
  const keep = SECTOR_KEEP[index];
  if (!keep) return [];
  const byC = new Map<string, SectorRow>();
  for (const r of rows) {
    const code = String(r.bstp_cls_code || '');
    if (!/^\d{4}$/.test(code) || !keep(+code) || byC.has(code)) continue;
    const sgn = String(r.prdy_vrss_sign || '');
    const neg = sgn === '4' || sgn === '5';
    const diff = Math.abs(fnum(r.bstp_nmix_prdy_vrss));
    const pct = Math.abs(fnum(r.bstp_nmix_prdy_ctrt));
    byC.set(code, {
      code,
      name: String(r.hts_kor_isnm || code).replace(/\s+/g, ' ').trim(),
      value: fnum(r.bstp_nmix_prpr),
      change: neg ? -diff : diff,
      changePct: neg ? -pct : pct,
      amount: fnum(r.acml_tr_pbmn),
    });
  }
  return [...byC.values()].sort((a, b) => (a.code < b.code ? -1 : 1));
}

/** [2026-11-30] program trading net buying of a market, 억원: 전체 = 차익 + 비차익 */
export interface ProgramDay {
  date: string;
  whole: number;
  nabt: number;
  arbt: number;
}
/** [2026-11-30] the day's running totals at a minute (t = epoch ms of that minute, KST hm 'HHMM') */
export interface ProgramMinute {
  t: number;
  hm: string;
  whole: number;
  nabt: number;
  arbt: number;
}
/** [2026-11-30] the market argument of 프로그램매매 종합현황 (FID_MRKT_CLS_CODE) for each domestic index card */
export const INDEX_PGM_MARKET: Record<string, 'K' | 'Q'> = { '0001': 'K', '1001': 'Q', '2001': 'K' };

/** [2026-11-30] 프로그램매매 종합현황(일별) (FHPPG04600001) output -> days, oldest first; the *_smtn_ntby_tr_pbmn sums (million KRW) -> 억원.
 *  Measured 2026-11-30 12:57: a FID_INPUT_DATE_1..2 range of one year gives 264 rows in one call, today's running total included. */
export function programDailyRowsToDays(rows: Record<string, string>[]): ProgramDay[] {
  const byD = new Map<string, ProgramDay>();
  for (const r of rows) {
    const d = String(r.stck_bsop_date || '');
    if (!/^\d{8}$/.test(d)) continue;
    byD.set(d, { date: d, whole: fnum(r.whol_smtn_ntby_tr_pbmn) / 100, nabt: fnum(r.nabt_smtn_ntby_tr_pbmn) / 100, arbt: fnum(r.arbt_smtn_ntby_tr_pbmn) / 100 });
  }
  return [...byD.values()].sort((a, b) => (a.date < b.date ? -1 : 1));
}

/** [2026-11-30] 프로그램매매 종합현황(시간) (FHPPG04600101) output (newest first, one row a minute, the last 30 minutes; no paging) ->
 *  the running totals of `date` by minute, oldest first */
export function programTodayRowsToMinutes(rows: Record<string, string>[], date: string): ProgramMinute[] {
  const byT = new Map<number, ProgramMinute>();
  for (const r of rows) {
    const raw = String(r.bsop_hour || '');
    const h = raw.padStart(6, '0');
    if (!raw || !/^([01]\d|2[0-3])[0-5]\d[0-5]\d$/.test(h)) continue;
    const t = kstAt(date, `${h.slice(0, 4)}00`);
    byT.set(t, { t, hm: h.slice(0, 4), whole: fnum(r.whol_smtn_ntby_tr_pbmn) / 100, nabt: fnum(r.nabt_smtn_ntby_tr_pbmn) / 100, arbt: fnum(r.arbt_smtn_ntby_tr_pbmn) / 100 });
  }
  return [...byT.values()].sort((a, b) => a.t - b.t);
}

/** [2026-11-30] the market argument of 시장별 투자자매매동향 for each domestic index card (KOSPI200 is a KOSPI sector) */
export const INDEX_INV_MARKET: Record<string, 'KSP' | 'KSQ'> = { '0001': 'KSP', '1001': 'KSQ', '2001': 'KSP' };

/** [2026-11-30] 시장별 투자자매매동향(일별) (FHPTJ04040000) output -> days, oldest first. person / foreign / institution are the net buy
 *  AMOUNTS in 억원 (the *_tr_pbmn fields are million KRW; the *_qty fields are thousand shares and mean little for a whole market);
 *  *Amt keep the million KRW. Measured 2026-11-30 12:49: one call gives 300 days back from FID_INPUT_DATE_1, today's row included. */
export function marketInvestorRowsToDays(rows: Record<string, string>[]): InvestorDay[] {
  const byD = new Map<string, InvestorDay>();
  for (const r of rows) {
    const d = String(r.stck_bsop_date || '');
    if (!/^\d{8}$/.test(d)) continue;
    const pa = fnum(r.prsn_ntby_tr_pbmn);
    const fa = fnum(r.frgn_ntby_tr_pbmn);
    const oa = fnum(r.orgn_ntby_tr_pbmn);
    const sgn = String(r.prdy_vrss_sign || '');
    const diff = Math.abs(fnum(r.bstp_nmix_prdy_vrss));
    byD.set(d, {
      date: d,
      person: pa / 100,
      foreign: fa / 100,
      institution: oa / 100,
      close: fnum(r.bstp_nmix_prpr) || undefined,
      change: sgn === '4' || sgn === '5' ? -diff : diff,
      personAmt: pa,
      foreignAmt: fa,
      institutionAmt: oa,
    });
  }
  return [...byD.values()].sort((a, b) => (a.date < b.date ? -1 : 1));
}

/** % change of the newest bar's close against the close `minutes` earlier, from bars of ONE day (bar start times, ascending).
 *  null when the day has no bar that old yet or the newest bar is older than `maxAgeMs` at `now` (a stale value is not shown). */
export function retOverMinutes(bars: { t: number; c: number }[], minutes: number, now: number, maxAgeMs = 5 * 60_000, sameDay = true): number | null {
  if (!bars.length) return null;
  const last = bars[bars.length - 1];
  if (now - last.t > maxAgeMs + 60_000 || now < last.t) return null;
  const day = Math.floor((last.t + 9 * 3600_000) / 86_400_000); // KST day
  const want = last.t - minutes * 60_000;
  let ref: { t: number; c: number } | null = null;
  for (const b of bars) {
    if (sameDay && Math.floor((b.t + 9 * 3600_000) / 86_400_000) !== day) continue;
    if (b.t <= want) ref = b;
    else break;
  }
  if (!ref || !(ref.c > 0) || want - ref.t > 5 * 60_000) return null;
  return (last.c / ref.c - 1) * 100;
}

/** result wrapper over IPC */
export type Res<T> = { ok: true; data: T } | { ok: false; error: string; code?: string };
