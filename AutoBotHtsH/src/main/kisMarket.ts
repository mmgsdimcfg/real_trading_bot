// Update log
// - [2026-12-24] type=perf owner=claude (user 2026-12-24: 틱 파일 없는 종목 틱봉이 봉 1개에 ~1 초) ticks() back-fill (no `until`, 3+ pages)
//   pages several time ranges at once (ticksParallel, TICK_WORKERS 4, range width from the trade density, carried in cursor.w);
//   only the unbroken part from the cursor is returned, the catch-up (`until`) stays serial
// - [2026-12-23] type=fix owner=claude (user 2026-12-23: 관심종목 / 일봉 / 분봉 종가가 모두 다름 - 073490 54,100 +5.25% / +6.08% /
//   53,300 +3.70%; user chose 정규장 종가 기준) KRX (non-NXT) symbols show the regular-session close everywhere outside the regular
//   session: (1) KIS J prices after 15:30 follow the 시간외 단일가 trades (12-23: 15:30 close 53,200, J price / day row 54,100) - the
//   watchlist rows, the quote and the newest day+ bar take the close of the J minute chart's 15:30 bar (regularClose(), one call per
//   symbol and phase); (2) the day+ charts of non-NXT symbols load J again (UN closes = the day's last trade incl. 시간외: 12-22 51,000
//   vs KRX 51,400 - the 2026-11-09 J/UN check (GS E&C 11/06 29,750 vs 29,800) had it the wrong way: J matches the collected 15:30
//   close); NXT symbols keep UN (통합); a cached UN chart of a non-NXT symbol is reloaded once; (3) stock day bars carry r = the official
//   previous close (close - prdy_vrss) for the change; (4) KRX minute charts end at the 15:30 bar (no 시간외 / empty fill bars)
// - [2026-12-21] type=fix owner=claude (user 2026-12-21: 피에스케이홀딩스 현재가 = today, the minute chart ends on an earlier day) the minute
//   chart cache kept its market code for good: once it fell back to KRX (J - e.g. the UN past days failed at start-up), later days
//   stayed J and missed the NXT bars (pre-market 08:00 - 08:50, after-market). J is now kept only while it holds today's bars.
//   (user: 투자자 표도) the investor table the same: its J fallback is kept for the day it was made only, then UN is asked again
// - [2026-12-20] type=fix owner=claude (user 2026-12-20: 관심목록 거래량 != 차트 거래량) the watchlist's NXT symbols on the real server
//   carry the integrated (UN) day totals like the daily chart (UN bars): KRX hours = the UN row (J if UN fails / has no price), NXT-only
//   hours = the NX row's price / change / ask / bid (latest NXT trade) with the UN volume / amount / open / high / low. Measured
//   12-18 동국제약 086450: J 164,034 + NX 71,949 = UN 235,983 (the chart); non-NXT symbols: J = UN
// - [2026-12-18] type=feat owner=copilot (investorIntraday(): 외국계 순매수추이 (kept for the day) + 외인·기관 추정가집계 of one stock,
//   the 차트+지수 window's intraday investor row)
// - [2026-12-15] type=fix (Index day+ charts paged back: inquire_daily_indexchartprice answers 50 rows a call, so the "< 90 rows =
//   last page" check stopped after one page (50 bars, no MA200). Index pages continue while a page has 50 rows. (Codex 75) an index
//   cache from before (no hv) is reloaded whole once; a refreshed page is grouped like the full load (week / month / year from daily
//   rows, its oldest, maybe partial group dropped); a failed day+ refresh answers the cached bars with a note instead of an error.
//   (Codex 76) daily rows are told by two bars in one period (not the first gap: Fri -> Mon is 3 days); a refreshed page that groups
//   into nothing new reloads the whole history; the cached answer of a failed refresh says so (cached: the window keeps its data).
//   (Codex 77) no rows from KIS with a cache (the J refresh, or the whole reload) is a failed refresh too - the cache is never
//   replaced by nothing). (Codex 78) KIS dates the running week / month / year bar by its newest day (20261214 -> 20261215): a refreshed
//   page replaces the cached bars of the same period (periodKey), not only of the same date - no second bar of one year)
// - [2026-12-16] type=fix (Codex review of the 잔고 "실시간" switch) an NXT row kept from an earlier call (failed NX call, up to 10
//   minutes old) carries the time it was read (WatchRow.at), so a newer realtime tick wins over it
// - [2026-12-02] type=fix (Watchlist before 09:00 (user 2026-12-02): one failed NX multi-price call put every NXT symbol on KRX for a
//   minute = yesterday's close with 0 change / volume while the chart kept moving. A failed call keeps the symbol's last NX row (same KST
//   day, up to 10 minutes old) and NX is asked again on the next poll; the one-minute KRX skip is only for a symbol NX answered without a price)
// - [2026-11-06] type=feat (MarketBackend on the KIS REST API (inquiry TRs only, through KisClient): quote, order book + expected price,
//   latest trades, minute charts (today: inquire_time_itemchartprice 30 bars/call paged back to 09:00; earlier days: inquire_time_dailychartprice
//   120 bars/call, real accounts only, up to 1 year), day / week / month / year charts (inquire_daily_itemchartprice 100 rows/call, adjusted
//   prices), index quote + chart, daily prices with foreign net buying, investor net buying, stock info (search_stock_info, labels from the
//   official repo's COLUMN_MAPPING), multi-symbol prices (30 per call), rankings (volume / amount / rise / fall / market cap) and news titles.
//   Charts are cached per code+kind; refresh=true fetches only the newest page and merges)
// - [2026-11-06] type=fix (Minute charts stopped at 15:20 and never showed NXT trading. NXT-tradable symbols (search_stock_info
//   cptt_trad_tr_psbl_yn = Y, not NXT-halted) now load minute bars with market code UN (KRX + NXT combined, 08:00 - 20:00) for today and
//   past days; other symbols keep J (KRX) with the first page asked from 16:00 so the 15:30 closing-auction bar is included. UN falls back
//   to J when it errors or returns nothing (e.g. paper server))
// - [2026-11-06] type=fix (isNxt() is public - the main process routes realtime trades / order book of NXT symbols to the combined TRs;
//   the REST trade list of NXT symbols uses UN too (falls back to J))
// - [2026-11-06] type=feat (ticks(): today's individual trades for tick charts (inquire_time_itemconclusion, 30 per call, paged backwards by
//   time, de-duplicated by accumulated volume; a second with more than 30 trades is stepped over and counted in `skipped`). tradeMarket()
//   picks UN only on the real server, matching the realtime routing, so REST and realtime accumulated volumes share one basis)
// - [2026-11-06] type=fix (Minute charts of N days showed N-1 days: the past query started at today and kept the newest N-1 dates, today
//   included. pastMinutes() now leaves out `skipDate` (today, already loaded) when counting and keeping dates, and gets one more day of
//   pages to read through it)

// - [2026-11-09] type=fix (Day / week / month / year charts of stocks load with market code UN on the real server (falls back to J on an
//   error or no rows). KIS J daily rows from 2026-09-14 on carry closes that differ from the real KRX close with the same volume (GS E&C
//   11/06 29,750 vs 29,800, 3S 1,150 vs 1,139), which moved MA / MACD / RSI / ADX away from the MTS; UN matches the exchange for
//   non-NXT symbols and is the combined KRX + NXT series (the MTS default "통합") for NXT symbols. The refresh uses the same code; a UN
//   refresh that errors or comes back empty reloads the whole history with J instead of keeping stale bars or mixing the two series)
// - [2026-11-12] type=fix (Prices stood still in NXT hours: the watchlist (intstock_multprice) and the current price / order book asked
//   KRX only (J). Watchlist: NXT symbols (stock master NXT flag) are asked with NX while KRX is closed (before 09:00, from 15:40) -
//   the TR takes a market code per symbol; a symbol NX has no price for falls back to its KRX row. Current price / order book of NXT
//   symbols on the real server use UN (KRX + NXT combined, like the charts and realtime), falling back to J)
// - [2026-11-19] type=perf (Charts open without waiting (user 2026-11-19): chart data is kept on disk (ChartStore, chartcache/) as well
//   as in memory. A request with a cached chart is answered at once (stale = true when it is older than the reuse window, and the
//   window then asks for a refresh right away). Refreshes fetch only what is missing: day+ charts the newest page (a full reload when
//   the cache is older than that page reaches or the adjusted prices of older bars changed, e.g. a split); minute charts today's
//   minutes back to the last cached bar of today and past days only for the dates not cached complete (a past day's minutes never
//   change) - before, every open past 30 s / 60 s paged the whole history again (minute charts: up to 26 + 7 pages per day))
// - [2026-11-20] type=feat (investorDaily(): about one year of daily investor net buying (개인 / 외국인 / 기관계, shares) from
//   investor_trade_by_stock_daily for the chart pane 투자자 누적. Paged backwards by date; kept in memory and on disk (inv_<code>), a
//   refresh asks only the newest page(s) until it reaches the cached rows (past days do not change); reused for INV_REUSE_MS; on an error
//   the cached rows are returned)
// - [2026-11-20] type=fix (The 투자자 누적 pane stayed empty: KIS answers this TR for today's date only after 15:40 - before that it returns
//   rt_cd 2 "TIME LIMIT 00:00 ~ 15:40" (OPSQ2001), so the first page failed and nothing was kept. Before 15:40 the first page is asked
//   from yesterday (and a TIME LIMIT answer steps one day back). 30 rows per call (checked 2026-11-20). Real server: market UN (KRX + NXT
//   combined, like the day charts), J when UN fails / is empty; the cache keeps the market code)
// - [2026-11-30] type=feat (Index window bar choice (user 2026-11-30): domestic index minute charts (업종 분봉조회 FHKUP03500200, KIS
//   builds n-minute bars, about 100 a call) and the futures index chart of every kind (minutes: 해외지수분봉조회 1-minute bars grouped
//   here; day..year: 해외 기간별시세 FHKST03030100, 100 rows a call). Both reused 20 - 60 s, memory only)
// - [2026-11-30] type=feat (indexInvestor(): investor net buying of an index's market (시장별 투자자매매동향(일별) FHPTJ04040000, about
//   300 days in one call, today's running total included), 억원, reused 60 s - the index window's 투자자 누적 pane / 오늘 순매수 line)
// - [2026-11-30] type=feat (indexProgram(): a year of daily program net buying of an index's market (프로그램매매 종합현황(일별)
//   FHPPG04600001, one call), reused 60 s; indexProgramToday(): the day's running totals by minute (종합현황(시간) FHPPG04600101 gives
//   only the last 30 minutes, no paging) collected per market across calls and kept on disk for the day (pgm_K / pgm_Q), reused 30 s)
// - [2026-11-30] type=feat (indexSectors(): the industry sectors of an index card (국내업종 구분별전체시세 FHPUP02140000; KOSDAQ needs two
//   calls), reused 30 s)
// - [2026-11-30] type=feat (indexBreadth(): rising / falling counts recorded by the app (KIS keeps no history): 국내업종 일자별지수
//   FHPUP02120000 gives the newest trading day + the counts (reused 20 s); every index() answer of a domestic index (the cards ask every
//   10 s) adds a sample too. Minutes of the session day + one count per day, on disk per index (brd_<code>), written at most every 30 s)
// - [2026-11-30] type=feat (The record also takes 신고가 / 신저가 counts (신고·신저 근접 순위 FHPST01870000 twice a minute-ish: every 60 s
//   from indexBreadth, at most 30 stocks a call) and the market's running investor totals (every indexInvestor answer with today's row))
// - [2026-11-30] type=feat (KOSPI200 futures (front quarterly contract): k200Futures() quote + basis (FHMIF10000000), chart code K200F ->
//   minute bars FHKIF03020200 (n x 60 s, about 100 a call), day / week / month FHKIF03020100 (100 rows a call), year from months.
//   USD/KRW: fxQuote() and chart code FX@KRW (해외 기간별시세 market X, day..year; minutes: a note, KIS has none))
// - [2026-11-30] type=feat (marketFunds() 국내 증시자금 종합 FHKST649100C0 (100 days a call, 3 calls, reused 10 min); indexAmounts()
//   지수 일자별 FHPUP02120000 output2 amounts (3 pages, reused 60 s); expIndex() 예상체결 전체지수 FHKUP11750000 in the auctions only;
//   viList() VI 현황 FHPST01390000 (reused 30 s, at most 30 rows))
// - [2026-11-30] type=feat (sectorReturns(): one page of daily index bars per sector (about 50 days, one call each, one after the
//   other), 5 / 20 trading-day change, reused 10 minutes)

import { KisClient, KisError } from './kisClient';
import type { ChartStore } from './chartCache';
import {
  dailyRowsToBars,
  fieldLabel,
  kisTime,
  minuteRowsToBars,
  multPriceParams,
  nxtOnlyHours,
  num,
  regularCloseOf,
  regularMinutes,
  signed,
  withRegularClose,
  toOrderBook,
  toConclusionTrades,
  toQuote,
  toRankRows,
  toTrades,
  toWatchRows,
  type TradeTick,
  type WatchRow,
  withDayTotals,
} from '../shared/kis';
import { resampleMinuteBars, weekBars, monthBars, yearBars, type Bar } from '../shared/price';
import type { ChartReq, ChartRes, TicksReq, TicksRes, DailyRow, IndexQuote, InfoField, InvestorDay, InvestorRow, MarketBackend, NewsRow, NqFutures, ProgramDay, ProgramMinute, RankReq, SectorRow, Breadth, BreadthCount, HighLow, MarketSample, KFutQuote, AmountDay, ExpIndex, FundsDay, ViList, SectorReturn } from '../shared/market';
import { estimateRows, foreignMemberRows, grossVolumes, mergeIntra, type IntraFlow } from '../shared/chartContext';
import { periodReturn, expPhase, fundsRowsOf, toExpIndex, VI_CAP, viRowsOf, FX_USD, futuresRowsToBars, HIGHLOW_CAP, highLowRowsOf, K200F, k200FrontCode, toKFutQuote, INDEX_INV_MARKET, INDEX_PGM_MARKET, INDEX_SECTOR_QUERIES, noteBreadthSample, sectorRowsOf, indexMinuteRowsToBars, marketInvestorRowsToDays, NQ_FUTURES, overseasPeriodRowsToBars, programDailyRowsToDays, programTodayRowsToMinutes, toNqFutures } from '../shared/market';
import { INDEXES } from '../shared/market';

const KST = 9 * 3600000;
const kstNow = () => new Date(Date.now() + KST);
const ymd = (d: Date) => d.toISOString().slice(0, 10).replace(/-/g, '');
const hms = (d: Date) => d.toISOString().slice(11, 19).replace(/:/g, '');
const rowsOf = (v: unknown): Record<string, string>[] => (Array.isArray(v) ? (v as Record<string, string>[]) : v && typeof v === 'object' ? [v as Record<string, string>] : []);
/** "HHMMSS" one second earlier ("000000" stays) */
const prevSecond = (h: string) => {
  const s = Math.max(0, +h.slice(0, 2) * 3600 + +h.slice(2, 4) * 60 + +h.slice(4, 6) - 1);
  return [Math.floor(s / 3600), Math.floor(s / 60) % 60, s % 60].map((v) => String(v).padStart(2, '0')).join('');
};
const secOf = (h: string) => +h.slice(0, 2) * 3600 + +h.slice(2, 4) * 60 + +h.slice(4, 6);
const hmsOfSec = (s: number) => [Math.floor(s / 3600), Math.floor(s / 60) % 60, s % 60].map((v) => String(v).padStart(2, '0')).join('');
/** [2026-12-24] tick back-fill: ranges paged at the same time, range width bounds (seconds) */
export const TICK_WORKERS = 4;
const TICK_SEG_MIN_S = 2;
const TICK_SEG_MAX_S = 900;
/** about this many pages per range (fewer = more overlap between ranges) */
const TICK_SEG_PAGES = 6;
/** unfinished back-fill ranges are kept this long for the next call */
const TICK_RUN_KEEP_MS = 120_000;
type TickSeg = { end: string; start: number; pages: TradeTick[][]; state: 'run' | 'done' | 'start' | 'cut'; hour: string; skipped: number };
const objOf = (v: unknown): Record<string, string> => (Array.isArray(v) ? (v[0] as Record<string, string>) || {} : ((v as Record<string, string>) || {}));

interface ChartCache {
  bars: Bar[];
  at: number;
  name?: string;
  days: number;
  /** market code the bars were loaded with (minute charts, and day+ charts of stocks) */
  mk?: MinMarket;
  /** [2026-11-19] minute charts: past dates (YYYYMMDD) whose minutes are all in `bars` */
  done?: string[];
  /** [2026-12-15] index day+ charts: IDX_HIST_V = loaded with the 50-row index pages (an older copy stops at 50 bars) */
  hv?: number;
}
const IDX_HIST_V = 2;
/** KIS returns week / month / year bars directly; a page that came back as daily rows is grouped here. `partial` (a newest-page
 *  refresh): its oldest group may miss days before the page - dropped, the cached bar stays */
function periodNorm(period: 'D' | 'W' | 'M' | 'Y', bars: Bar[], partial = false): Bar[] {
  if (period === 'D' || bars.length < 2) return bars;
  const g = period === 'W' ? weekBars(bars) : period === 'M' ? monthBars(bars) : yearBars(bars);
  // (Codex 76) period bars already: grouping merges nothing (every bar in its own period)
  if (g.length === bars.length) return bars;
  return partial ? g.slice(1) : g;
}
/** [2026-12-15] (Codex 78) the period a bar belongs to: the KST date (D), the Monday of its week (W), YYYYMM (M), YYYY (Y) */
function periodKey(period: 'D' | 'W' | 'M' | 'Y', t: number): string {
  const d = dayOf(t);
  if (period === 'M') return d.slice(0, 6);
  if (period === 'Y') return d.slice(0, 4);
  if (period === 'D') return d;
  const u = new Date(Date.UTC(+d.slice(0, 4), +d.slice(4, 6) - 1, +d.slice(6, 8)));
  return ymd(new Date(u.getTime() - ((u.getUTCDay() + 6) % 7) * 86400000));
}
/** [2026-11-19] adjusted closes of older bars moved more than this (split / rights issue): reload the whole history */
const ADJ_TOL = 0.005;
const dayOf = (t: number) => ymd(new Date(t + KST));
const hmsOf = (t: number) => hms(new Date(t + KST));
const mergeBars = (...lists: Bar[][]): Bar[] => {
  const map = new Map<number, Bar>();
  for (const l of lists) for (const b of l) map.set(b.t, b);
  return [...map.values()].sort((a, b) => a.t - b.t);
};

/** [2026-11-20] investor net buying: reuse window, history kept (days back from today), page limit of one load */
const INV_REUSE_MS = 5 * 60000;
const INV_DAYS = 372;
const INV_PAGES = 15;
/** [2026-11-23] rows carry close / change / amounts from this cache version on; older saved rows are loaded again */
const INV_V = 3;
interface InvCache {
  rows: InvestorDay[];
  at: number;
  /** the rows are complete from this date (YYYYMMDD) on */
  from: string;
  mk?: 'J' | 'UN';
  v?: number;
}
const prevYmd = (d: string) => ymd(new Date(Date.UTC(+d.slice(0, 4), +d.slice(4, 6) - 1, +d.slice(6, 8)) - 86400000));

/** minute chart market code: J = KRX only, UN = KRX + NXT combined */
type MinMarket = 'J' | 'UN';
/** first page time (asked a little after the last bar; a future time returns up to now) / earliest bar of a session */
const SESSION: Record<MinMarket, { open: string; close: string; pagesPerDay: number }> = {
  // KRX 09:00 - 15:30 (closing auction 15:20 - 15:30, its bar is stamped 15:30)
  J: { open: '090000', close: '160000', pagesPerDay: 4 },
  // NXT pre-market 08:00 - 08:50, main 09:00 - 15:20, after-market 15:30 - 20:00 (+ KRX in between)
  UN: { open: '080000', close: '200000', pagesPerDay: 7 },
};

export class KisMarket implements MarketBackend {
  readonly kind = 'kis' as const;
  private charts = new Map<string, ChartCache>();
  /** NXT tradability per code (search_stock_info), kept for the session */
  private nxt = new Map<string, Promise<boolean>>();
  /** [2026-12-24] tick back-fill ranges fetched past the returned part, per code (ticksParallel) */
  private tickRuns = new Map<string, { key: string; segs: TickSeg[]; nextEnd: number; width: number; at: number }>();

  /** codes whose NX row came back without a price -> asked with J until this time (epoch ms) */
  private nxSkip = new Map<string, number>();
  /** [2026-12-02] the last NX watchlist row with a price per code - shown when an NX call fails */
  private nxLast = new Map<string, { row: WatchRow; at: number }>();

  /** `nxtHint`: NXT flag of the stock master (true / false; undefined = not known) - no API call; `disk`: chart data kept across runs */
  constructor(
    readonly client: KisClient,
    private nxtHint: (code: string) => boolean | undefined = () => undefined,
    private disk: ChartStore | null = null,
  ) {}

  /** [2026-11-19] cached chart of `key`: memory, else the disk copy (per server: real / paper) */
  private cachedChart(key: string): ChartCache | undefined {
    let hit = this.charts.get(key);
    if (!hit && this.disk) {
      const d = this.disk.get<ChartCache>(`${this.client.env}_${key}`);
      if (d && Array.isArray(d.bars) && d.bars.length) this.charts.set(key, (hit = d));
    }
    return hit;
  }

  private keepChart(key: string, c: ChartCache): void {
    this.charts.set(key, c);
    this.disk?.put(`${this.client.env}_${key}`, c);
  }

  /** [2026-12-23] cached regular close per code: `key` = the phase it was read in (regPhase) */
  private regClose = new Map<string, { key: string; v: { date: string; close: number } | null; retry?: number }>();

  /** [2026-12-23] today's KRX open-day flag (chk_holiday opnd_yn, one call a day; a failed call = open, asked again in 10 minutes) */
  private openDay: { day: string; open: boolean; retry?: number } | null = null;
  private async openToday(day: string): Promise<boolean> {
    const c = this.openDay;
    if (c && c.day === day && !(c.retry && Date.now() >= c.retry)) return c.open;
    try {
      const r = await this.client.get('chk_holiday', { BASS_DT: day, CTX_AREA_FK: '', CTX_AREA_NK: '' });
      const row = rowsOf(r.output).find((o) => o.bass_dt === day);
      this.openDay = row ? { day, open: row.opnd_yn !== 'N' } : { day, open: true, retry: Date.now() + 600_000 };
    } catch {
      this.openDay = { day, open: true, retry: Date.now() + 600_000 };
    }
    return this.openDay.open;
  }

  /** [2026-12-23] KRX's regular session is not running: weekend (w), a weekday holiday (h), before 09:00 (p), from 15:31 (a) - the
   *  key of the regular close read in this phase (it cannot change inside it); null = 09:00 - 15:31 of an open day (KIS's J price is
   *  the regular one then) */
  private async regPhase(now = kstNow()): Promise<string | null> {
    const day = ymd(now);
    const dow = now.getUTCDay();
    if (dow === 0 || dow === 6) return `${day}w`;
    const h = hms(now);
    if (h < '090000') return `${day}p`;
    if (h >= '153100') return `${day}a`;
    return (await this.openToday(day)) ? null : `${day}h`;
  }

  /** [2026-12-23] (user 12-23: 정규장 종가 기준) the newest trading day's KRX regular-session close (the J minute chart's 15:30 bar)
   *  while the regular session is not running; null = session running / unknown (a failed call is asked again after a minute) */
  async regularClose(code: string): Promise<{ date: string; close: number } | null> {
    const now = kstNow();
    const key = await this.regPhase(now);
    if (!key) return null;
    const hit = this.regClose.get(code);
    if (hit && hit.key === key && !(hit.retry && Date.now() >= hit.retry)) return hit.v;
    // (Copilot 12-23) a failed call, or today's close read before 16:00 without its 15:30 bar (KIS may not have built it yet right
    // after 15:30), is kept for a minute only: no call storm on every refresh, no pre-auction price kept for the evening
    const retry = Date.now() + 60_000;
    try {
      const r = await this.client.get('inquire_time_itemchartprice', {
        FID_ETC_CLS_CODE: '',
        FID_COND_MRKT_DIV_CODE: 'J',
        FID_INPUT_ISCD: code,
        FID_INPUT_HOUR_1: '153000',
        FID_PW_DATA_INCU_YN: 'N',
      });
      const rc = regularCloseOf(rowsOf(r.output2));
      const v = rc ? { date: rc.date, close: rc.close } : null;
      const early = key === `${ymd(now)}a` && hms(now) < '160000' && (!rc || (rc.date === ymd(now) && !rc.auction));
      this.regClose.set(code, early ? { key, v, retry } : { key, v });
      return v;
    } catch {
      this.regClose.set(code, { key, v: hit && hit.key === key ? hit.v : null, retry });
      return hit && hit.key === key ? hit.v : null;
    }
  }

  /** [2026-12-23] a KRX (non-NXT) symbol's J price row with the regular close outside the regular session */
  private async regularRow<T extends { price: number; change: number; changePct: number }>(code: string, row: T): Promise<T> {
    if (!(row.price > 0)) return row;
    const rc = await this.regularClose(code);
    return rc ? withRegularClose(row, rc.close) : row;
  }

  async quote(code: string) {
    if ((await this.tradeMarket(code)) === 'UN') {
      try {
        const r = await this.client.get('inquire_price', { FID_COND_MRKT_DIV_CODE: 'UN', FID_INPUT_ISCD: code });
        const q = toQuote(code, objOf(r.output));
        if (q.price > 0) return q;
      } catch {
        /* combined market not served -> KRX */
      }
    }
    const r = await this.client.get('inquire_price', { FID_COND_MRKT_DIV_CODE: 'J', FID_INPUT_ISCD: code });
    const q = toQuote(code, objOf(r.output));
    // [2026-12-23] KRX symbols: the regular close after 15:30 (an NXT symbol on this J fallback keeps KIS's price; the paper server
    // is J only - no NXT lookup there)
    return this.client.env === 'real' && (await this.isNxt(code)) ? q : this.regularRow(code, q);
  }

  async orderbook(code: string) {
    if ((await this.tradeMarket(code)) === 'UN') {
      try {
        const r = await this.client.get('inquire_asking_price_exp_ccn', { FID_COND_MRKT_DIV_CODE: 'UN', FID_INPUT_ISCD: code });
        const ob = toOrderBook(objOf(r.output1), objOf(r.output2));
        if (ob.asks.length || ob.bids.length) return ob;
      } catch {
        /* combined market not served -> KRX */
      }
    }
    const r = await this.client.get('inquire_asking_price_exp_ccn', { FID_COND_MRKT_DIV_CODE: 'J', FID_INPUT_ISCD: code });
    return toOrderBook(objOf(r.output1), objOf(r.output2));
  }

  async trades(code: string) {
    if ((await this.tradeMarket(code)) === 'UN') {
      try {
        const r = await this.client.get('inquire_ccnl', { FID_COND_MRKT_DIV_CODE: 'UN', FID_INPUT_ISCD: code });
        const rows = rowsOf(r.output);
        if (rows.length) return toTrades(rows);
      } catch {
        /* combined market not served -> KRX */
      }
    }
    const r = await this.client.get('inquire_ccnl', { FID_COND_MRKT_DIV_CODE: 'J', FID_INPUT_ISCD: code });
    return toTrades(rowsOf(r.output));
  }

  /** market code for trades / ticks: UN (KRX + NXT) for NXT symbols on the real server - the same rule as the realtime routing in
   *  main/index.ts, so REST and realtime accumulated volumes (the trade identity) are on the same basis */
  async tradeMarket(code: string): Promise<'J' | 'UN'> {
    return this.client.env === 'real' && (await this.isNxt(code)) ? 'UN' : 'J';
  }

  /**
   * today's individual trades, newest first, paged backwards by time (inquire_time_itemconclusion, 30 per call, trades at or before
   * FID_INPUT_HOUR_1). Pages overlap at the boundary second and are de-duplicated by accumulated volume; when a whole page is one second
   * (more than 30 trades in it) the rest of that second cannot be reached and the next page starts one second earlier.
   */
  async ticks(req: TicksReq): Promise<TicksRes> {
    const mk = await this.tradeMarket(req.code);
    const { open, close } = SESSION[mk];
    const now = hms(kstNow());
    const hour0 = req.cursor?.hour || (now > close ? close : now);
    const pages = Math.max(1, Math.min(20, req.pages || 1));
    // [2026-12-24] a back-fill (no `until`) asks several time ranges at once; the catch-up stops at `until` and stays one by one
    if (req.until === undefined && pages >= 3) return this.ticksParallel(req, mk, open, hour0, pages);
    let hour = hour0;
    let minAcml = req.cursor?.acml ?? Infinity;
    const out: TradeTick[] = [];
    let skipped = 0;
    let next: TicksRes['next'] = null;
    for (let p = 0; p < pages; p++) {
      const r = await this.client.get('inquire_time_itemconclusion', { FID_COND_MRKT_DIV_CODE: mk, FID_INPUT_ISCD: req.code, FID_INPUT_HOUR_1: hour });
      const page = toConclusionTrades(rowsOf(r.output2));
      if (!page.length) break;
      for (const t of page) if ((t.acml as number) < minAcml) out.push(t);
      minAcml = Math.min(minAcml, ...page.map((t) => t.acml as number));
      const earliest = page[page.length - 1].time;
      let nextHour = earliest;
      if (earliest >= hour && page.length >= 30) {
        // a full page of the asked second only (more than 30 trades in it): step to the previous second
        nextHour = prevSecond(hour);
        skipped++;
      }
      next = page.length < 30 || nextHour < open ? null : { hour: nextHour, acml: minAcml };
      if (!next || (req.until !== undefined && minAcml <= req.until)) break;
      hour = nextHour;
    }
    return { trades: out, next, skipped };
  }

  /**
   * [2026-12-24] (user: 틱 파일 없는 종목의 틱봉이 봉 1개에 ~1 초) one page after the other waited a whole KIS answer (~0.5 s) for
   * every 30 trades. Now the time before the cursor is cut into ranges (width from the trade density: about TICK_SEG_PAGES pages
   * each) and TICK_WORKERS ranges are paged at the same time (the client rate limit still spaces the calls). Each range is paged
   * back like the serial loop until a page reaches the range before it. Only the unbroken part from the cursor down is returned, so
   * the answer has the same form as the serial one; ranges after one that ran out of calls are kept (tickRuns) and the next call
   * with that cursor goes on with them instead of asking them again.
   */
  private async ticksParallel(req: TicksReq, mk: 'J' | 'UN', open: string, hour0: string, pages: number): Promise<TicksRes> {
    const openSec = secOf(open);
    const acml0 = req.cursor?.acml ?? Infinity;
    const day = ymd(kstNow());
    const saved = this.tickRuns.get(req.code);
    this.tickRuns.delete(req.code); // this call owns it (a second call at the same time starts its own)
    const resume = saved && saved.key === `${mk}|${day}|${hour0}|${acml0}` && Date.now() - saved.at < TICK_RUN_KEEP_MS && saved.width > 0 ? saved : null;
    const segs: TickSeg[] = resume ? resume.segs : [];
    let width = resume ? resume.width : Math.max(0, Math.min(TICK_SEG_MAX_S, Math.floor(Number(req.cursor?.w) || 0)));
    let nextEnd = resume ? resume.nextEnd : secOf(hour0);
    let ended = segs.some((s) => s.state === 'start');
    let budget = pages;
    let err: unknown = null;
    const noteSpan = (page: TradeTick[]) => {
      if (page.length < 30) return;
      const span = secOf(page[0].time) - secOf(page[page.length - 1].time) + 1;
      width = Math.max(TICK_SEG_MIN_S, Math.min(TICK_SEG_MAX_S, span * TICK_SEG_PAGES));
    };
    const make = (start: number): TickSeg => {
      const s: TickSeg = { end: hmsOfSec(nextEnd), start, pages: [], state: 'run', hour: hmsOfSec(nextEnd), skipped: 0 };
      nextEnd = start - 1;
      segs.push(s);
      return s;
    };
    // an unfinished range first (newest first), then a new one before the oldest
    const take = (): TickSeg | null => {
      if (budget <= 0 || err) return null;
      const w = segs.find((s) => s.state === 'cut');
      if (w) {
        w.state = 'run';
        return w;
      }
      return ended || nextEnd < openSec ? null : make(Math.max(openSec, nextEnd - Math.max(TICK_SEG_MIN_S, width) + 1));
    };
    const runSeg = async (s: TickSeg, onFirst?: () => void) => {
      try {
        for (;;) {
          if (budget <= 0 || err) {
            s.state = 'cut';
            return;
          }
          budget--;
          const r = await this.client.get('inquire_time_itemconclusion', { FID_COND_MRKT_DIV_CODE: mk, FID_INPUT_ISCD: req.code, FID_INPUT_HOUR_1: s.hour });
          const page = toConclusionTrades(rowsOf(r.output2));
          if (page.length) s.pages.push(page);
          noteSpan(page);
          if (onFirst) {
            // the first range of a back-fill without a width: its start comes from the first page
            if (!width) width = TICK_SEG_MIN_S;
            s.start = Math.max(openSec, secOf(s.end) - width + 1);
            nextEnd = s.start - 1;
            onFirst();
            onFirst = undefined;
          }
          if (page.length < 30) {
            // nothing more before this page: the start of the day
            s.state = 'start';
            ended = true;
            return;
          }
          const earliest = page[page.length - 1].time;
          let nextHour = earliest;
          if (earliest >= s.hour) {
            // a full page of the asked second only (more than 30 trades in it): step to the previous second
            nextHour = prevSecond(s.hour);
            s.skipped++;
          }
          if (nextHour < open) {
            s.state = 'start';
            ended = true;
            return;
          }
          s.hour = nextHour;
          if (secOf(nextHour) < s.start) {
            s.state = 'done'; // the range before this one covers the rest
            // (agy 1 P1, agy 2 P1) the page reached past the start of this range: nothing traded between its earliest second and the
            // asked hour except this page, so the next new range starts at that second - a stretch without trades (after the close,
            // the NXT break, a halt) costs one call instead of one per range. Every range made already starts above it (no overlap)
            if (secOf(nextHour) < nextEnd) nextEnd = secOf(nextHour);
            return;
          }
        }
      } catch (e) {
        err = err || e;
        s.state = 'cut'; // s.hour is still the hour of the failed call
      }
    };
    const worker = async () => {
      for (let s = take(); s; s = take()) await runSeg(s);
    };
    const n = Math.min(TICK_WORKERS, pages);
    if (!segs.length && !width) {
      // without a width (first call of a back-fill) the first range's start is set from its first page and the others wait for it
      const first = make(nextEnd);
      let ready: () => void = () => undefined;
      const go = new Promise<void>((r) => (ready = r));
      const head = runSeg(first, () => ready()).finally(() => ready()); // a failed first call must not leave the others waiting
      await go;
      await Promise.all([head.then(worker), ...Array.from({ length: n - 1 }, worker)]);
    } else await Promise.all(Array.from({ length: n }, worker));
    // the unbroken part from the cursor down, filtered like the serial loop (acml below everything taken so far)
    const out: TradeTick[] = [];
    let minAcml = acml0;
    let skipped = 0;
    let next: TicksRes['next'] = null;
    let i = 0;
    for (; i < segs.length; i++) {
      const s = segs[i];
      skipped += s.skipped;
      for (const page of s.pages) {
        for (const t of page) if ((t.acml as number) < minAcml) out.push(t);
        minAcml = Math.min(minAcml, ...page.map((t) => t.acml as number));
      }
      if (s.state === 'done') {
        next = { hour: s.hour, acml: minAcml, w: width }; // its last page covers down to s.hour (the range after it, if any, overlaps)
        continue;
      }
      next = s.state === 'start' ? null : { hour: s.hour, acml: minAcml, w: width };
      break;
    }
    // (agy 1 P1) a call that fails without a trade keeps nothing: the retry starts over (no range kept with width 0)
    if (err && !out.length) throw err;
    if (next && i < segs.length) {
      // keep the unfinished range (its trades are in this answer) and the ranges after it for the next call
      const rest = segs.slice(i);
      rest[0] = { ...rest[0], pages: [], skipped: 0 };
      const now = Date.now();
      for (const [k, v] of this.tickRuns) if (now - v.at >= TICK_RUN_KEEP_MS) this.tickRuns.delete(k);
      this.tickRuns.set(req.code, { key: `${mk}|${day}|${next.hour}|${next.acml}`, segs: rest, nextEnd, width, at: now });
    }
    return { trades: out, next, skipped };
  }

  // ---- charts ----

  /** true when the symbol also trades on NXT (and is not halted there); errors -> false and retried next time */
  isNxt(code: string): Promise<boolean> {
    // the stock master says it is not an NXT symbol: no API call needed
    if (this.nxtHint(code) === false) return Promise.resolve(false);
    let p = this.nxt.get(code);
    if (!p) {
      p = this.client
        .get('search_stock_info', { PRDT_TYPE_CD: '300', PDNO: code })
        .then((r) => {
          const o = objOf(r.output);
          return o.cptt_trad_tr_psbl_yn === 'Y' && o.nxt_tr_stop_yn !== 'Y';
        })
        .catch(() => {
          this.nxt.delete(code);
          return false;
        });
      this.nxt.set(code, p);
    }
    return p;
  }

  /** today's 1-minute bars, newest page first; `pages` = how far back (30 bars per page); `stopAt` = HHMMSS of the newest bar already held */
  private async todayMinutes(code: string, pages: number, mk: MinMarket = 'J', stopAt = ''): Promise<{ bars: Bar[]; name?: string }> {
    const now = kstNow();
    const { open, close } = SESSION[mk];
    let hour = hms(now) > close ? close : hms(now);
    const today = ymd(now);
    const rows: Record<string, string>[] = [];
    let name: string | undefined;
    for (let p = 0; p < pages; p++) {
      const r = await this.client.get('inquire_time_itemchartprice', {
        FID_ETC_CLS_CODE: '',
        FID_COND_MRKT_DIV_CODE: mk,
        FID_INPUT_ISCD: code,
        FID_INPUT_HOUR_1: hour,
        FID_PW_DATA_INCU_YN: 'N',
      });
      name = name || objOf(r.output1).hts_kor_isnm;
      const page = rowsOf(r.output2).filter((o) => o.stck_bsop_date === today);
      if (!page.length) break;
      rows.push(...page);
      const earliest = page.reduce((a, o) => (o.stck_cntg_hour < a ? o.stck_cntg_hour : a), page[0].stck_cntg_hour);
      if (earliest <= open || (stopAt && earliest <= stopAt)) break;
      // next page ends one minute before the earliest bar received
      const h = +earliest.slice(0, 2);
      const m = +earliest.slice(2, 4) - 1;
      hour = `${String(m < 0 ? h - 1 : h).padStart(2, '0')}${String((m + 60) % 60).padStart(2, '0')}00`;
    }
    return { bars: minuteRowsToBars(rows), name };
  }

  /** earlier days' 1-minute bars (real accounts), paged backwards from (date, hour) until `days` trading days are covered */
  private async pastMinutes(code: string, fromDate: string, days: number, mk: MinMarket = 'J', skipDate = '', known: Map<string, Bar[]> = new Map()): Promise<{ bars: Bar[]; dates: string[]; done: string[] }> {
    if (this.client.env !== 'real' || days <= 0) return { bars: [], dates: [], done: [] };
    const { open, close, pagesPerDay } = SESSION[mk];
    const rows: Record<string, string>[] = [];
    const dates = new Set<string>();
    /** [2026-11-19] complete dates taken from the cache instead of the server */
    const fromCache: Bar[] = [];
    let date = fromDate;
    let hour = close;
    const prevDay = (d: string) => ymd(new Date(Date.UTC(+d.slice(0, 4), +d.slice(4, 6) - 1, +d.slice(6, 8)) - 86400000));
    // [2026-11-19] start before `skipDate` (today, loaded by todayMinutes) instead of paging through it (up to 7 calls per refresh);
    // a holiday date returns the trading day before it, like the day change below
    if (skipDate && date === skipDate) date = prevDay(date);
    /** the oldest kept date is complete (paged past it, or cached complete) */
    let complete = false;
    for (let p = 0; p < (days + (skipDate ? 1 : 0)) * pagesPerDay + 2; p++) {
      if (date !== skipDate && known.has(date)) {
        // [2026-11-19] this date and the cached ones before it are complete: no more server pages for them
        const used = [...known.keys()].filter((d) => d <= date && !fromCache.some((b) => dayOf(b.t) === d));
        for (const d of used) (fromCache.push(...known.get(d)!), dates.add(d));
        if (dates.size >= days) {
          complete = true;
          break;
        }
        const oldest = [...known.keys()].sort()[0];
        date = prevDay(oldest);
        hour = close;
        known = new Map([...known].filter(([d]) => d < oldest));
        continue;
      }
      const r = await this.client.get('inquire_time_dailychartprice', {
        FID_COND_MRKT_DIV_CODE: mk,
        FID_INPUT_ISCD: code,
        FID_INPUT_HOUR_1: hour,
        FID_INPUT_DATE_1: date,
        FID_PW_DATA_INCU_YN: 'Y',
        FID_FAKE_TICK_INCU_YN: '',
      });
      const page = rowsOf(r.output2).filter((o) => o.stck_bsop_date && o.stck_cntg_hour);
      if (!page.length) break;
      // paging follows the whole page; rows of `skipDate` (loaded by todayMinutes) are not kept or counted
      for (const o of page) {
        if (o.stck_bsop_date === skipDate) continue;
        rows.push(o);
        dates.add(o.stck_bsop_date);
      }
      const last = page.reduce((a, o) => (o.stck_bsop_date + o.stck_cntg_hour < a.stck_bsop_date + a.stck_cntg_hour ? o : a), page[0]);
      if (dates.size > days) {
        complete = true;
        break;
      }
      date = last.stck_bsop_date;
      const h = +last.stck_cntg_hour.slice(0, 2);
      const m = +last.stck_cntg_hour.slice(2, 4) - 1;
      hour = `${String(m < 0 ? h - 1 : h).padStart(2, '0')}${String((m + 60) % 60).padStart(2, '0')}00`;
      if (hour < open) {
        // continue with the previous calendar day (KIS skips holidays when there is no data)
        date = prevDay(date);
        hour = close;
      }
    }
    const keep = [...dates].sort().slice(-days);
    const fetched = minuteRowsToBars(rows.filter((o) => keep.includes(o.stck_bsop_date)));
    // [2026-11-19] dates kept complete in the cache (never asked again); an unfinished oldest date (page limit) is asked next time
    const done = complete ? keep : keep.slice(1);
    return { bars: mergeBars(fromCache.filter((b) => keep.includes(dayOf(b.t))), fetched), dates: keep, done };
  }

  /** [2026-12-23] market of a stock's day+ chart: UN (통합) for NXT symbols on the real server, else J (KRX - the UN closes of a KRX
   *  symbol are its last trade incl. 시간외 단일가, not the KRX close) */
  private async periodMarket(code: string, index: boolean): Promise<MinMarket> {
    return !index && this.client.env === 'real' && (await this.isNxt(code)) ? 'UN' : 'J';
  }

  /** [2026-12-23] the newest day+ bar of a KRX symbol outside the regular session: the regular close (its high / low widened to it) */
  private async withRegularBar(code: string, period: 'D' | 'W' | 'M' | 'Y', index: boolean, res: ChartRes): Promise<ChartRes> {
    if (index || !res.bars.length || (await this.periodMarket(code, false)) === 'UN') return res;
    const rc = await this.regularClose(code);
    const last = res.bars[res.bars.length - 1];
    if (!rc || last.c === rc.close || periodKey(period, last.t) !== periodKey(period, kisTime(rc.date))) return res;
    const bar = { ...last, c: rc.close, h: Math.max(last.h, rc.close), l: Math.min(last.l, rc.close) };
    return { ...res, bars: [...res.bars.slice(0, -1), bar] };
  }

  private async periodBars(code: string, period: 'D' | 'W' | 'M' | 'Y', index: boolean, pages: number, mk: MinMarket = 'J'): Promise<{ bars: Bar[]; name?: string }> {
    let date2 = ymd(kstNow());
    const rows: Record<string, string>[] = [];
    let name: string | undefined;
    for (let p = 0; p < pages; p++) {
      const r = index
        ? await this.client.get('inquire_daily_indexchartprice', {
            FID_COND_MRKT_DIV_CODE: 'U',
            FID_INPUT_ISCD: code,
            FID_INPUT_DATE_1: '19900101',
            FID_INPUT_DATE_2: date2,
            FID_PERIOD_DIV_CODE: period,
          })
        : await this.client.get('inquire_daily_itemchartprice', {
            FID_COND_MRKT_DIV_CODE: mk,
            FID_INPUT_ISCD: code,
            FID_INPUT_DATE_1: '19900101',
            FID_INPUT_DATE_2: date2,
            FID_PERIOD_DIV_CODE: period,
            FID_ORG_ADJ_PRC: '0',
          });
      name = name || objOf(r.output1).hts_kor_isnm;
      const page = rowsOf(r.output2).filter((o) => o.stck_bsop_date);
      if (!page.length) break;
      rows.push(...page);
      const earliest = page.reduce((a, o) => (o.stck_bsop_date < a ? o.stck_bsop_date : a), page[0].stck_bsop_date);
      // a full page: 100 rows (stocks) / 50 rows (indexes) - a shorter one is the last
      if (page.length < (index ? 45 : 90)) break;
      const d = new Date(Date.UTC(+earliest.slice(0, 4), +earliest.slice(4, 6) - 1, +earliest.slice(6, 8)) - 86400000);
      date2 = ymd(d);
    }
    return { bars: dailyRowsToBars(rows, !index && period === 'D'), name };
  }

  async chart(req: ChartReq): Promise<ChartRes> {
    const { code, kind } = req;
    if (kind === 'tick') return { bars: [], note: '틱봉은 실시간 체결(웹소켓)로 만듭니다 - 창을 연 뒤부터 쌓입니다.' };
    if (req.index && code === NQ_FUTURES.code) return this.futuresChart(req);
    if (req.index && code === K200F.code) return this.kfutChart(req);
    if (req.index && code === FX_USD.code) {
      if (kind === 'min') return { bars: [], note: '원/달러는 분봉이 없습니다 (KIS 해외 기간별시세) - 일·주·월·년봉으로 보세요.' };
      return this.overseasPeriodChart(FX_USD.code, FX_USD.market, req);
    }
    if (req.index && kind === 'min') return this.indexMinutes(code, Math.max(1, req.n));
    if (kind === 'min') {
      const days = Math.max(1, Math.min(20, req.days || 1));
      const key = `${code}|min|`;
      const hit = this.cachedChart(key);
      const out = (c: ChartCache, stale = false): ChartRes => {
        const note =
          days > 1 && this.client.env !== 'real' ? '모의투자 접속은 지난 날짜 분봉을 조회할 수 없어 오늘만 표시합니다.' : !c.bars.length ? '분봉 데이터가 없습니다 (장 시작 전이거나 거래가 없음).' : undefined;
        // [2026-12-23] KRX (J) minutes end at the 15:30 closing-auction bar (no 시간외 단일가 / empty fill bars after it)
        const base = c.mk === 'UN' ? c.bars : regularMinutes(c.bars);
        return { bars: resampleMinuteBars(base, Math.max(1, req.n)), name: c.name, note, ...(stale ? { stale } : {}) };
      };
      // [2026-11-19] a cached chart answers at once; an old one says so (the window refreshes right away)
      if (hit && hit.days >= days && !req.refresh) return out(hit, Date.now() - hit.at >= 30000);
      const c = await this.loadMinutes(code, days, hit);
      this.keepChart(key, c);
      return out(c);
    }
    // day / week / month / year
    const period = kind === 'day' ? 'D' : kind === 'week' ? 'W' : kind === 'month' ? 'M' : 'Y';
    const key = `${code}|${period}|${req.index ? 'i' : ''}`;
    const index = !!req.index;
    let hit = this.cachedChart(key);
    // [2026-12-23] a KRX symbol's chart cached with UN (before 1.1.98_003: closes incl. 시간외): loaded again whole with J. (An NXT
    // symbol's J copy after a failed UN load stays - periodChart keeps that fallback as before)
    if (hit && !index && hit.mk === 'UN' && (await this.periodMarket(code, false)) === 'J') hit = undefined;
    if (hit && !req.refresh) return this.withRegularBar(code, period, index, { bars: hit.bars, name: hit.name, ...(Date.now() - hit.at >= 60000 ? { stale: true } : {}) });
    try {
      return await this.withRegularBar(code, period, index, await this.periodChart(code, period, index, key, hit));
    } catch (e) {
      // [2026-12-15] (Codex 75) a failed refresh keeps the cached chart on screen - no stale flag (the chart window would ask again
      // at once, in a loop while KIS fails)
      if (hit) return { bars: hit.bars, name: hit.name, note: '최신 시세를 받지 못해 저장된 차트를 표시합니다.', cached: true };
      throw e;
    }
  }

  /** day+ chart from the server: the newest page merged into the cache when it fits, else the whole history */
  private async periodChart(code: string, period: 'D' | 'W' | 'M' | 'Y', index: boolean, key: string, hit: ChartCache | undefined): Promise<ChartRes> {
    /** a UN refresh failed: reload the whole history with J, so the bars never mix the two series */
    let forceJ = false;
    // [2026-12-15] (Codex 75) an index copy from before the 50-row paging: the whole history once (MA200 needs more than 50 bars)
    if (hit && !(index && (hit.hv ?? 0) < IDX_HIST_V)) {
      let fresh: { bars: Bar[] } | null = null;
      try {
        fresh = await this.periodBars(code, period, index, 1, hit.mk || 'J');
      } catch (e) {
        if (hit.mk !== 'UN') throw e;
      }
      // (Codex 77) no rows beside a cache: a failed refresh (the cached answer), not "nothing new"
      if (fresh && !fresh.bars.length && hit.mk !== 'UN') throw new Error('KIS 응답에 봉이 없습니다');
      if (fresh && (fresh.bars.length || hit.mk !== 'UN')) {
        const page = periodNorm(period, fresh.bars, true);
        // (Codex 76) a page that groups into nothing (one period of daily rows) cannot update the newest bar: the whole history
        if (this.newestPageFits(hit.bars, page) && !(fresh.bars.length && !page.length)) {
          // (Codex 78) the page's periods replace the cached bars of the same period (the running bar's date moves)
          const keys = new Set(page.map((b) => periodKey(period, b.t)));
          const bars = mergeBars(hit.bars.filter((b) => !keys.has(periodKey(period, b.t))), page);
          this.keepChart(key, { ...hit, bars, at: Date.now() });
          return { bars, name: hit.name };
        }
        // the cache is older than the newest page reaches, or older adjusted prices changed: whole history again
      } else forceJ = true;
    }
    const pages = period === 'D' ? 5 : period === 'W' ? 3 : period === 'M' ? 3 : 1;
    // [2026-12-23] UN only for NXT symbols (a KRX symbol's UN close is its last trade incl. 시간외 단일가)
    let mk: MinMarket = !forceJ ? await this.periodMarket(code, index) : 'J';
    let res: { bars: Bar[]; name?: string } | null = null;
    if (mk === 'UN') {
      try {
        res = await this.periodBars(code, period, false, pages, 'UN');
      } catch {
        /* UN not served -> J */
      }
      if (!res?.bars.length) (mk = 'J'), (res = null);
    }
    const got = res ?? (await this.periodBars(code, period, index, pages, 'J'));
    const bars = periodNorm(period, got.bars);
    const name = got.name;
    if (!bars.length && hit?.bars.length) throw new Error('KIS 응답에 봉이 없습니다');
    this.keepChart(key, { bars, at: Date.now(), name: name || hit?.name, days: 1, mk, ...(index ? { hv: IDX_HIST_V } : {}) });
    return { bars, name };
  }

  /** [2026-11-30] short-lived answers of the index window's minute / futures charts (the window polls every 30 - 60 s) */
  private idxCharts = new Map<string, { at: number; res: ChartRes }>();
  private async reuse(key: string, maxAgeMs: number, load: () => Promise<ChartRes>): Promise<ChartRes> {
    const hit = this.idxCharts.get(key);
    if (hit && Date.now() - hit.at < maxAgeMs) return hit.res;
    const res = await load();
    this.idxCharts.set(key, { at: Date.now(), res });
    return res;
  }

  /** [2026-11-30] domestic index minute bars (업종 분봉조회): KIS builds the n-minute bars itself; one call gives about 100 of them
   *  (today first, then the days before) */
  private indexMinutes(code: string, n: number): Promise<ChartRes> {
    return this.reuse(`${code}|imin|${n}`, 20_000, async () => {
      const r = await this.client.get('inquire_time_indexchartprice_kr', {
        FID_COND_MRKT_DIV_CODE: 'U',
        FID_ETC_CLS_CODE: '0',
        FID_INPUT_ISCD: code,
        FID_INPUT_HOUR_1: String(n * 60),
        FID_PW_DATA_INCU_YN: 'Y',
      });
      const bars = indexMinuteRowsToBars(rowsOf(r.output2));
      return { bars, name: objOf(r.output1).hts_kor_isnm, ...(bars.length ? {} : { note: '지수 분봉 데이터가 없습니다.' }) };
    });
  }

  /** [2026-11-30] the futures index (delayed about 10 minutes): minutes from 해외지수분봉조회 (1-minute bars, grouped here),
   *  day / week / month / year from 해외 기간별시세 (100 rows a call, paged back) */
  private futuresChart(req: ChartReq): Promise<ChartRes> {
    if (req.kind === 'min') {
      const n = Math.max(1, req.n);
      return this.reuse(`${NQ_FUTURES.code}|min|${n}`, 30_000, async () => {
        const f = await this.nqFutures();
        return { bars: resampleMinuteBars(f.bars, n), name: f.name, note: f.bars.length ? undefined : '선물 분봉 데이터가 없습니다.' };
      });
    }
    return this.overseasPeriodChart(NQ_FUTURES.code, NQ_FUTURES.market, req);
  }

  /** [2026-11-30] overseas index / FX period bars (해외 기간별시세), paged back 100 rows a call */
  private overseasPeriodChart(code: string, market: string, req: ChartReq): Promise<ChartRes> {
    const period = req.kind === 'day' ? 'D' : req.kind === 'week' ? 'W' : req.kind === 'month' ? 'M' : 'Y';
    const pages = period === 'D' ? 3 : period === 'Y' ? 1 : 2;
    return this.reuse(`${code}|${period}`, 60_000, async () => {
      let date2 = ymd(kstNow());
      const rows: Record<string, string>[] = [];
      let name: string | undefined;
      for (let p = 0; p < pages; p++) {
        const r = await this.client.get('inquire_daily_chartprice', {
          FID_COND_MRKT_DIV_CODE: market,
          FID_INPUT_ISCD: code,
          FID_INPUT_DATE_1: '19900101',
          FID_INPUT_DATE_2: date2,
          FID_PERIOD_DIV_CODE: period,
        });
        name = name || objOf(r.output1).hts_kor_isnm;
        const page = rowsOf(r.output2).filter((o) => o.stck_bsop_date);
        if (!page.length) break;
        rows.push(...page);
        if (page.length < 100) break;
        const earliest = page.reduce((a, o) => (o.stck_bsop_date < a ? o.stck_bsop_date : a), page[0].stck_bsop_date);
        date2 = ymd(new Date(Date.UTC(+earliest.slice(0, 4), +earliest.slice(4, 6) - 1, +earliest.slice(6, 8)) - 86400000));
      }
      return { bars: overseasPeriodRowsToBars(rows), name: name?.trim() };
    });
  }

  /** [2026-11-30] the 업종 panel's 1주 / 1개월: each sector's daily closes (one page), reused 10 minutes */
  private secRet = new Map<string, { at: number; rows: SectorReturn[] }>();
  private secRetBusy = new Map<string, Promise<SectorReturn[]>>();
  async sectorReturns(code: string): Promise<SectorReturn[]> {
    const hit = this.secRet.get(code);
    if (hit && Date.now() - hit.at < 600_000) return hit.rows;
    let p = this.secRetBusy.get(code);
    if (!p) {
      p = (async () => {
        const secs = await this.indexSectors(code);
        const rows: SectorReturn[] = [];
        for (const s of secs) {
          try {
            const { bars } = await this.periodBars(s.code, 'D', true, 1);
            const closes = bars.map((b) => b.c);
            rows.push({ code: s.code, w1: periodReturn(closes, 5), m1: periodReturn(closes, 20) });
          } catch {
            rows.push({ code: s.code, w1: NaN, m1: NaN });
          }
        }
        this.secRet.set(code, { at: Date.now(), rows });
        return rows;
      })().finally(() => this.secRetBusy.delete(code));
      this.secRetBusy.set(code, p);
    }
    return p;
  }

  /** [2026-11-30] 증시자금: 3 calls of 100 days, paged back by date; reused 10 minutes (the data changes once a day) */
  private funds: { at: number; rows: FundsDay[] } | null = null;
  async marketFunds(): Promise<FundsDay[]> {
    if (this.funds && Date.now() - this.funds.at < 600_000) return this.funds.rows;
    const map = new Map<string, FundsDay>();
    let date = '';
    for (let p = 0; p < 3; p++) {
      const r = await this.client.get('mktfunds', { FID_INPUT_DATE_1: date });
      const got = fundsRowsOf(rowsOf(r.output));
      if (!got.length) break;
      for (const g of got) map.set(g.date, g);
      if (got.length < 90) break;
      date = prevYmd(got[0].date);
    }
    const rows = [...map.values()].sort((a, b) => (a.date < b.date ? -1 : 1));
    this.funds = { at: Date.now(), rows };
    return rows;
  }

  /** [2026-11-30] daily traded amount of an index (지수 일자별, 100 rows a call, 3 pages), 억원; reused 60 s */
  private amounts = new Map<string, { at: number; rows: AmountDay[] }>();
  async indexAmounts(code: string): Promise<AmountDay[]> {
    const hit = this.amounts.get(code);
    if (hit && Date.now() - hit.at < 60_000) return hit.rows;
    const map = new Map<string, AmountDay>();
    let date = ymd(kstNow());
    for (let p = 0; p < 3; p++) {
      const r = await this.client.get('inquire_index_daily_price', { FID_PERIOD_DIV_CODE: 'D', FID_COND_MRKT_DIV_CODE: 'U', FID_INPUT_ISCD: code, FID_INPUT_DATE_1: date });
      const page = rowsOf(r.output2).filter((o) => /^\d{8}$/.test(o.stck_bsop_date || ''));
      if (!page.length) break;
      for (const o of page) map.set(o.stck_bsop_date, { date: o.stck_bsop_date, amount: (num(o.acml_tr_pbmn) || 0) / 100 });
      if (page.length < 90) break;
      date = prevYmd(page.reduce((m, o) => (o.stck_bsop_date < m ? o.stck_bsop_date : m), page[0].stck_bsop_date));
    }
    const rows = [...map.values()].sort((a, b) => (a.date < b.date ? -1 : 1));
    this.amounts.set(code, { at: Date.now(), rows });
    return rows;
  }

  /** [2026-11-30] 예상지수: only in the auctions (08:30 - 09:00 open, 15:20 - 15:30 close), else null without a call */
  async expIndex(code: string): Promise<ExpIndex | null> {
    const phase = expPhase(hms(kstNow()).slice(0, 4));
    if (!phase) return null;
    const mk = code === '1001' ? 'Q' : 'K';
    const r = await this.client.get('exp_total_index', { FID_MRKT_CLS_CODE: mk, FID_COND_MRKT_DIV_CODE: 'U', FID_COND_SCR_DIV_CODE: '11175', FID_INPUT_ISCD: code, FID_MKOP_CLS_CODE: phase === 'open' ? '1' : '2' });
    return toExpIndex(objOf(r.output1), phase);
  }

  /** [2026-11-30] today's VI stocks of the index's market (KOSPI / KOSPI200 -> 거래소, KOSDAQ -> 코스닥), reused 30 s */
  private vi = new Map<string, { at: number; v: ViList }>();
  async viList(code: string): Promise<ViList> {
    const mk = code === '1001' ? 'Q' : 'K';
    const hit = this.vi.get(mk);
    if (hit && Date.now() - hit.at < 30_000) return hit.v;
    const r = await this.client.get('inquire_vi_status', {
      FID_DIV_CLS_CODE: '0',
      FID_COND_SCR_DIV_CODE: '20139',
      FID_MRKT_CLS_CODE: mk,
      FID_INPUT_ISCD: '',
      FID_RANK_SORT_CLS_CODE: '0',
      FID_INPUT_DATE_1: ymd(kstNow()),
      FID_TRGT_CLS_CODE: '',
      FID_TRGT_EXLS_CLS_CODE: '',
    });
    const raw = rowsOf(r.output);
    const v = { rows: viRowsOf(raw), capped: raw.length >= VI_CAP };
    this.vi.set(mk, { at: Date.now(), v });
    return v;
  }

  /** [2026-11-30] KOSPI200 futures (front contract) quote; the card asks every 10 s */
  async k200Futures(): Promise<KFutQuote> {
    const { code } = k200FrontCode(Date.now());
    const r = await this.client.get('fo_inquire_price', { FID_COND_MRKT_DIV_CODE: 'F', FID_INPUT_ISCD: code });
    const o = objOf(r.output1);
    if (!o.futs_prpr) throw new Error(`선물 시세 없음 (${code})`);
    return toKFutQuote(code, o, objOf(r.output3), ymd(kstNow()));
  }

  /** [2026-11-30] USD/KRW quote (the period TR's output1), reused 30 s */
  private fxHit: { at: number; q: IndexQuote } | null = null;
  async fxQuote(): Promise<IndexQuote> {
    if (this.fxHit && Date.now() - this.fxHit.at < 30_000) return this.fxHit.q;
    const now = kstNow();
    const r = await this.client.get('inquire_daily_chartprice', {
      FID_COND_MRKT_DIV_CODE: FX_USD.market,
      FID_INPUT_ISCD: FX_USD.code,
      FID_INPUT_DATE_1: ymd(new Date(now.getTime() - 14 * 86400000)),
      FID_INPUT_DATE_2: ymd(now),
      FID_PERIOD_DIV_CODE: 'D',
    });
    const o = objOf(r.output1);
    const q: IndexQuote = {
      code: FX_USD.code,
      name: FX_USD.name,
      value: num(o.ovrs_nmix_prpr),
      change: signed(o.ovrs_nmix_prdy_vrss, o.prdy_vrss_sign),
      changePct: signed(o.prdy_ctrt, o.prdy_vrss_sign),
      sign: o.prdy_vrss_sign,
      open: num(o.ovrs_prod_oprc),
      high: num(o.ovrs_prod_hgpr),
      low: num(o.ovrs_prod_lwpr),
    };
    if (!(q.value > 0)) throw new Error('환율 시세 없음');
    this.fxHit = { at: Date.now(), q };
    return q;
  }

  /** [2026-11-30] KOSPI200 futures chart (front contract): minutes from FHKIF03020200 (KIS builds n-minute bars), periods FHKIF03020100 */
  private kfutChart(req: ChartReq): Promise<ChartRes> {
    const { code } = k200FrontCode(Date.now());
    const name = `${K200F.name} ${code}`;
    if (req.kind === 'min' || req.kind === 'tick') {
      const n = Math.max(1, req.n);
      return this.reuse(`${code}|kmin|${n}`, 20_000, async () => {
        const now = kstNow();
        const h = hms(now);
        const r = await this.client.get('fo_time_chartprice', {
          FID_COND_MRKT_DIV_CODE: 'F',
          FID_INPUT_ISCD: code,
          FID_HOUR_CLS_CODE: String(n * 60),
          FID_PW_DATA_INCU_YN: 'Y',
          FID_FAKE_TICK_INCU_YN: 'N',
          FID_INPUT_DATE_1: ymd(now),
          FID_INPUT_HOUR_1: h > '154500' || h < '084500' ? '154500' : h,
        });
        const bars = futuresRowsToBars(rowsOf(r.output2));
        return { bars, name, note: bars.length ? undefined : '선물 분봉 데이터가 없습니다.' };
      });
    }
    const period = req.kind === 'day' ? 'D' : req.kind === 'week' ? 'W' : 'M';
    const pages = period === 'D' ? 3 : period === 'W' ? 2 : 1;
    return this.reuse(`${code}|k${period}`, 60_000, async () => {
      let date2 = ymd(kstNow());
      const rows: Record<string, string>[] = [];
      for (let p = 0; p < pages; p++) {
        const r = await this.client.get('fo_daily_chartprice', { FID_COND_MRKT_DIV_CODE: 'F', FID_INPUT_ISCD: code, FID_INPUT_DATE_1: '20000101', FID_INPUT_DATE_2: date2, FID_PERIOD_DIV_CODE: period });
        const page = rowsOf(r.output2).filter((o) => o.stck_bsop_date);
        if (!page.length) break;
        rows.push(...page);
        if (page.length < 100) break;
        const earliest = page.reduce((a, o) => (o.stck_bsop_date < a ? o.stck_bsop_date : a), page[0].stck_bsop_date);
        date2 = ymd(new Date(Date.UTC(+earliest.slice(0, 4), +earliest.slice(4, 6) - 1, +earliest.slice(6, 8)) - 86400000));
      }
      const bars = futuresRowsToBars(rows);
      return { bars: req.kind === 'year' ? yearBars(bars) : bars, name, note: '현재 근월물만 (만기 전 월물 이어붙이지 않음)' };
    });
  }

  /**
   * [2026-11-19] the newest page can be merged into the cached bars: it reaches back into them (no hole between) and the older bars
   * they share have the same adjusted close (the newest two may still change)
   */
  private newestPageFits(cached: Bar[], page: Bar[]): boolean {
    if (!page.length || !cached.length) return !!cached.length;
    if (page[0].t > cached[cached.length - 1].t) return false;
    const byT = new Map(cached.map((b) => [b.t, b]));
    for (const b of page.slice(0, -2)) {
      const o = byT.get(b.t);
      if (o && o.c > 0 && Math.abs(b.c / o.c - 1) > ADJ_TOL) return false;
    }
    return true;
  }

  /**
   * [2026-11-19] minute chart of `days` trading days, reusing the cache: today's minutes back to the newest cached bar of today,
   * past days from the server only for dates not cached complete
   */
  private async loadMinutes(code: string, days: number, hit: ChartCache | undefined): Promise<ChartCache> {
    const today = ymd(kstNow());
    // [2026-12-21] (user: 현재가 is today's NXT price, the chart stops at an earlier day) the market of the cache was kept for good:
    // a KRX fallback (J - UN gave no bars once) stayed J on later days, and J has no bars before 09:00 (NXT pre-market) or after
    // 15:30. The fallback is kept only while it holds today's bars; otherwise the symbol's own market (UN for NXT) is tried again
    const want: MinMarket = (await this.isNxt(code)) ? 'UN' : 'J';
    let mk: MinMarket = hit?.mk && (hit.mk === want || hit.bars.some((b) => dayOf(b.t) === today)) ? hit.mk : want;
    const cachedToday = hit && hit.mk === mk ? hit.bars.filter((b) => dayOf(b.t) === today) : [];
    let name = hit?.name;
    let todayBars: Bar[];
    if (cachedToday.length) {
      // from now back to the newest cached bar (refetched: it may have been unfinished)
      const fresh = await this.todayMinutes(code, mk === 'UN' ? 26 : 15, mk, hmsOf(cachedToday[cachedToday.length - 1].t));
      todayBars = mergeBars(cachedToday, fresh.bars);
      name = fresh.name || name;
    } else {
      const pages = mk === 'UN' ? 26 : 15;
      let t: { bars: Bar[]; name?: string } = { bars: [] };
      if (mk === 'UN') {
        try {
          t = await this.todayMinutes(code, pages, 'UN');
        } catch {
          /* combined market not served (paper server) -> KRX */
        }
        if (!t.bars.length) {
          const krx = await this.todayMinutes(code, 15, 'J');
          // before 08:00 both are empty: keep UN so past days include NXT; otherwise KRX answered and UN did not
          if (krx.bars.length) (t = krx), (mk = 'J');
        }
      } else t = await this.todayMinutes(code, pages, 'J');
      todayBars = t.bars;
      name = t.name || name;
    }
    const first = todayBars[0];
    const fromDate = first ? dayOf(first.t) : today;
    const pastDays = todayBars.length ? days - 1 : days;
    const skip = todayBars.length ? fromDate : '';
    // complete past dates of the cache (same market code only - J and UN minutes differ)
    const known = new Map<string, Bar[]>();
    if (hit && hit.mk === mk) for (const d of hit.done || []) if (d !== today) known.set(d, hit.bars.filter((b) => dayOf(b.t) === d));
    let past: { bars: Bar[]; dates: string[]; done: string[] } = { bars: [], dates: [], done: [] };
    const knownDates = [...known.keys()].sort();
    if (pastDays > 0 && hit && dayOf(hit.at) === today && knownDates.length >= pastDays) {
      // already worked out today which past dates belong to the chart (they cannot change during the day): no server call
      const use = knownDates.slice(-pastDays);
      past = { bars: mergeBars(...use.map((d) => known.get(d)!)), dates: use, done: use };
    } else if (pastDays > 0) {
      past = await this.pastMinutes(code, fromDate, pastDays, mk, skip, known).catch((e) => (mk === 'UN' ? { bars: [], dates: [], done: [] } : Promise.reject(e)));
      if (!past.bars.length && mk === 'UN' && !todayBars.length) (past = await this.pastMinutes(code, fromDate, pastDays, 'J', skip)), (mk = 'J');
    }
    return { bars: mergeBars(past.bars, todayBars), at: Date.now(), name, days, mk, done: past.done.filter((d) => d !== today) };
  }

  // ---- tables ----

  async daily(code: string): Promise<DailyRow[]> {
    const r = await this.client.get('inquire_daily_price', { FID_COND_MRKT_DIV_CODE: 'J', FID_INPUT_ISCD: code, FID_PERIOD_DIV_CODE: 'D', FID_ORG_ADJ_PRC: '0' });
    return rowsOf(r.output).map((o) => ({
      date: o.stck_bsop_date,
      open: num(o.stck_oprc),
      high: num(o.stck_hgpr),
      low: num(o.stck_lwpr),
      close: num(o.stck_clpr),
      change: signed(o.prdy_vrss, o.prdy_vrss_sign),
      changePct: num(o.prdy_ctrt),
      volume: num(o.acml_vol) || 0,
      foreignNet: num(o.frgn_ntby_qty),
      foreignRate: num(o.hts_frgn_ehrt),
    }));
  }

  async investor(code: string): Promise<InvestorRow[]> {
    const r = await this.client.get('inquire_investor', { FID_COND_MRKT_DIV_CODE: 'J', FID_INPUT_ISCD: code });
    return rowsOf(r.output)
      .filter((o) => o.stck_bsop_date)
      .map((o) => ({
        date: o.stck_bsop_date,
        close: num(o.stck_clpr),
        change: signed(o.prdy_vrss, o.prdy_vrss_sign),
        gross: grossVolumes(o),
        person: num(o.prsn_ntby_qty),
        foreign: num(o.frgn_ntby_qty),
        institution: num(o.orgn_ntby_qty),
        personAmt: num(o.prsn_ntby_tr_pbmn),
        foreignAmt: num(o.frgn_ntby_tr_pbmn),
        institutionAmt: num(o.orgn_ntby_tr_pbmn),
      }));
  }

  /** [2026-12-18] 차트+지수 intraday investor row: 외국계 순매수추이 rows (KIS sends the latest part of the day) are kept for the
   *  day and merged with the 외인·기관 추정가집계 slots; one answer reused 30 s */
  private intra = new Map<string, { date: string; at: number; rows: IntraFlow[]; global: IntraFlow[] }>();
  private intraBusy = new Map<string, Promise<IntraFlow[]>>();
  async investorIntraday(code: string): Promise<IntraFlow[]> {
    const hit = this.intra.get(code);
    if (hit && Date.now() - hit.at < 30_000) return hit.rows;
    let p = this.intraBusy.get(code);
    if (!p) {
      p = (async () => {
        const date = ymd(kstNow());
        const [est, mem] = await Promise.allSettled([
          this.client.get('investor_trend_estimate', { MKSC_SHRN_ISCD: code }),
          this.client.get('frgnmem_pchs_trend', { FID_COND_MRKT_DIV_CODE: 'J', FID_INPUT_ISCD: code, FID_INPUT_ISCD_2: '99999' }),
        ]);
        if (est.status === 'rejected' && mem.status === 'rejected') throw est.reason;
        const prev = this.intra.get(code);
        const keep = prev && prev.date === date ? prev.global : [];
        const global = mergeIntra(keep, mem.status === 'fulfilled' ? foreignMemberRows(rowsOf(mem.value.output)) : []);
        const rows = mergeIntra(global, est.status === 'fulfilled' ? estimateRows(rowsOf(est.value.output2)) : []);
        this.intra.set(code, { date, at: Date.now(), rows, global });
        return rows;
      })()
        .catch((e) => {
          // [2027-01-01] the rows carry no date: only a recent answer stands in for a failed call
          if (hit?.rows.length && Date.now() - hit.at < 300_000) return hit.rows;
          throw e;
        })
        .finally(() => this.intraBusy.delete(code));
      this.intraBusy.set(code, p);
    }
    return p;
  }

  private inv = new Map<string, InvCache>();
  private invBusy = new Map<string, Promise<InvestorDay[]>>();

  async investorDaily(code: string): Promise<InvestorDay[]> {
    let hit = this.inv.get(code);
    if (!hit && this.disk) {
      const d = this.disk.get<InvCache>(`${this.client.env}_inv_${code}`);
      if (d && Array.isArray(d.rows) && d.v === INV_V) this.inv.set(code, (hit = d));
    }
    if (hit && hit.rows.length && Date.now() - hit.at < INV_REUSE_MS && dayOf(hit.at) === ymd(kstNow())) return hit.rows;
    let p = this.invBusy.get(code);
    if (!p) {
      p = this.loadInvestor(code, hit).finally(() => this.invBusy.delete(code));
      this.invBusy.set(code, p);
    }
    return p;
  }

  private async loadInvestor(code: string, hit: InvCache | undefined): Promise<InvestorDay[]> {
    // [2026-12-21] (user: the investor table too) a KRX fallback (J - UN failed once) is kept for the day it was made only: on a
    // later day UN (KRX + NXT) is asked again (was: J for good)
    const keepJ = hit?.mk === 'J' && dayOf(hit.at) === ymd(kstNow());
    const mk: 'J' | 'UN' = this.client.env === 'real' && !keepJ ? 'UN' : 'J';
    try {
      return await this.loadInvestorMk(code, hit?.mk === mk || (!hit?.mk && mk === 'J') ? hit : undefined, mk);
    } catch (e) {
      if (mk !== 'UN') throw e;
      return this.loadInvestorMk(code, hit?.mk === 'J' ? hit : undefined, 'J');
    }
  }

  private async loadInvestorMk(code: string, hit: InvCache | undefined, mk: 'J' | 'UN'): Promise<InvestorDay[]> {
    const now = kstNow();
    const today = ymd(now);
    const start = ymd(new Date(now.getTime() - INV_DAYS * 86400000));
    const cached = (hit?.rows || []).filter((r) => r.date >= start);
    const newest = cached.length ? cached[cached.length - 1].date : '';
    const covered = !!hit && cached.length > 0 && (hit.from || '99999999') <= start;
    const map = new Map(cached.map((r) => [r.date, r]));
    // today's rows are served only after 15:40 (before: rt_cd 2 "TIME LIMIT 00:00 ~ 15:40")
    let date = hms(now) < '154000' ? prevYmd(today) : today;
    let from = start;
    let limited = 0;
    try {
      for (let page = 0; page < INV_PAGES; page++) {
        let r;
        try {
          r = await this.client.get('investor_trade_by_stock_daily', { FID_COND_MRKT_DIV_CODE: mk, FID_INPUT_ISCD: code, FID_INPUT_DATE_1: date, FID_ORG_ADJ_PRC: '', FID_ETC_CLS_CODE: '' });
        } catch (e) {
          const k = e as KisError;
          if (page === 0 && limited++ < 2 && (k.code === 'OPSQ2001' || /TIME LIMIT/i.test(k.message))) {
            date = prevYmd(date);
            page--;
            continue;
          }
          throw e;
        }
        const got = rowsOf(r.output2)
          .filter((o) => /^\d{8}$/.test(o.stck_bsop_date || '') && o.stck_bsop_date <= date)
          .map((o) => ({
            date: o.stck_bsop_date,
            gross: grossVolumes(o),
            person: num(o.prsn_ntby_qty) || 0,
            foreign: num(o.frgn_ntby_qty) || 0,
            institution: num(o.orgn_ntby_qty) || 0,
            close: num(o.stck_clpr),
            change: signed(o.prdy_vrss, o.prdy_vrss_sign),
            personAmt: num(o.prsn_ntby_tr_pbmn),
            foreignAmt: num(o.frgn_ntby_tr_pbmn),
            institutionAmt: num(o.orgn_ntby_tr_pbmn),
          }));
        if (!got.length) {
          if (page === 0 && mk === 'UN' && !cached.length) throw new Error('UN: no rows');
          break;
        }
        for (const g of got) map.set(g.date, g);
        const oldest = got.reduce((m, g) => (g.date < m ? g.date : m), got[0].date);
        // the page reached the cached rows (older days do not change) and the cache already goes back far enough
        if (newest && oldest <= newest && covered) break;
        if (oldest <= start) break;
        const next = prevYmd(oldest);
        if (next >= date) break;
        date = next;
        if (page === INV_PAGES - 1) from = oldest; // page limit: complete only back to here
      }
    } catch (e) {
      if (cached.length) return cached;
      throw e;
    }
    const rows = [...map.values()].filter((r) => r.date >= start).sort((a, b) => (a.date < b.date ? -1 : 1));
    const c: InvCache = { rows, at: Date.now(), from: covered ? start : from, mk, v: INV_V };
    this.inv.set(code, c);
    this.disk?.put(`${this.client.env}_inv_${code}`, c);
    return rows;
  }

  /** [2026-11-30] the index window's 투자자 누적 pane: one call of 시장별 투자자매매동향(일별) gives about 300 days back from today, today's
   *  running total included during the session. Reused for 60 s (the window asks again every minute; every bar kind shares it) */
  private idxInv = new Map<string, { at: number; rows: InvestorDay[] }>();
  private idxInvBusy = new Map<string, Promise<InvestorDay[]>>();
  async indexInvestor(code: string): Promise<InvestorDay[]> {
    const mk = INDEX_INV_MARKET[code];
    if (!mk) throw new Error(`투자자 동향이 없는 지수: ${code}`);
    const hit = this.idxInv.get(code);
    if (hit && Date.now() - hit.at < 60_000) return hit.rows;
    let p = this.idxInvBusy.get(code);
    if (!p) {
      p = (async () => {
        const today = ymd(kstNow());
        const r = await this.client.get('inquire_investor_daily_by_market', {
          FID_COND_MRKT_DIV_CODE: 'U',
          FID_INPUT_ISCD: code,
          FID_INPUT_DATE_1: today,
          FID_INPUT_ISCD_1: mk,
          FID_INPUT_DATE_2: today,
          FID_INPUT_ISCD_2: code,
        });
        const rows = marketInvestorRowsToDays(rowsOf(r.output)).filter((d) => d.date <= today);
        // [2026-11-30] today's running totals go into the market record (장중 투자자 추이)
        const last = rows[rows.length - 1];
        if (last && last.date === today) this.noteBreadth(code, { invP: last.person, invF: last.foreign, invO: last.institution });
        if (rows.length || !hit) this.idxInv.set(code, { at: Date.now(), rows });
        return rows.length || !hit ? rows : hit.rows;
      })()
        .catch((e) => {
          if (hit?.rows.length) return hit.rows;
          throw e;
        })
        .finally(() => this.idxInvBusy.delete(code));
      this.idxInvBusy.set(code, p);
    }
    return p;
  }

  /** [2026-11-30] program trading net buying of an index's market, one year by day (one call, today included), reused 60 s */
  private pgmDaily = new Map<string, { at: number; rows: ProgramDay[] }>();
  private pgmDailyBusy = new Map<string, Promise<ProgramDay[]>>();
  async indexProgram(code: string): Promise<ProgramDay[]> {
    const mk = INDEX_PGM_MARKET[code];
    if (!mk) throw new Error(`프로그램 매매가 없는 지수: ${code}`);
    const hit = this.pgmDaily.get(mk);
    if (hit && Date.now() - hit.at < 60_000) return hit.rows;
    let p = this.pgmDailyBusy.get(mk);
    if (!p) {
      p = (async () => {
        const now = kstNow();
        const r = await this.client.get('comp_program_trade_daily', {
          FID_COND_MRKT_DIV_CODE: 'J',
          FID_MRKT_CLS_CODE: mk,
          FID_INPUT_DATE_1: ymd(new Date(now.getTime() - 372 * 86400000)),
          FID_INPUT_DATE_2: ymd(now),
        });
        const rows = programDailyRowsToDays(rowsOf(r.output));
        if (rows.length || !hit) this.pgmDaily.set(mk, { at: Date.now(), rows });
        return rows.length || !hit ? rows : hit.rows;
      })()
        .catch((e) => {
          if (hit?.rows.length) return hit.rows;
          throw e;
        })
        .finally(() => this.pgmDailyBusy.delete(mk));
      this.pgmDailyBusy.set(mk, p);
    }
    return p;
  }

  /** [2026-11-30] the newest trading day's running program totals by minute. KIS gives the last 30 minutes only, so each answer is
   *  merged into what was collected before for that day (memory + disk). The day is the daily list's newest date (a weekend / pre-market
   *  answer belongs to the last session, not to the calendar day) */
  private pgmMin = new Map<string, { date: string; at: number; rows: ProgramMinute[] }>();
  private pgmMinBusy = new Map<string, Promise<ProgramMinute[]>>();
  async indexProgramToday(code: string): Promise<ProgramMinute[]> {
    const mk = INDEX_PGM_MARKET[code];
    if (!mk) throw new Error(`프로그램 매매가 없는 지수: ${code}`);
    let hit = this.pgmMin.get(mk);
    if (!hit && this.disk) {
      const d = this.disk.get<{ date: string; rows: ProgramMinute[] }>(`${this.client.env}_pgm_${mk}`);
      if (d && typeof d.date === 'string' && Array.isArray(d.rows)) this.pgmMin.set(mk, (hit = { date: d.date, rows: d.rows, at: 0 }));
    }
    if (hit && Date.now() - hit.at < 30_000) return hit.rows;
    let p = this.pgmMinBusy.get(mk);
    if (!p) {
      p = (async () => {
        const days = await this.indexProgram(code);
        const date = days.length ? days[days.length - 1].date : ymd(kstNow());
        const r = await this.client.get('comp_program_trade_today', {
          FID_COND_MRKT_DIV_CODE: 'J',
          FID_MRKT_CLS_CODE: mk,
          FID_SCTN_CLS_CODE: '',
          FID_INPUT_ISCD: '',
          FID_COND_MRKT_DIV_CODE1: '',
          FID_INPUT_HOUR_1: '',
        });
        const got = programTodayRowsToMinutes(rowsOf(r.output), date);
        const prev = this.pgmMin.get(mk);
        const map = new Map((prev && prev.date === date ? prev.rows : []).map((m) => [m.t, m]));
        for (const g of got) map.set(g.t, g);
        const rows = [...map.values()].sort((a, b) => a.t - b.t);
        this.pgmMin.set(mk, { date, rows, at: Date.now() });
        this.disk?.put(`${this.client.env}_pgm_${mk}`, { date, rows });
        return rows;
      })()
        .catch((e) => {
          if (hit?.rows.length) return hit.rows;
          throw e;
        })
        .finally(() => this.pgmMinBusy.delete(mk));
      this.pgmMinBusy.set(mk, p);
    }
    return p;
  }

  /** [2026-11-30] the index window's 업종 panel: industry sectors with their change, reused 30 s (the panel asks every 30 s) */
  private sectors = new Map<string, { at: number; rows: SectorRow[] }>();
  private sectorsBusy = new Map<string, Promise<SectorRow[]>>();
  async indexSectors(code: string): Promise<SectorRow[]> {
    const qs = INDEX_SECTOR_QUERIES[code];
    if (!qs) throw new Error(`업종 시세가 없는 지수: ${code}`);
    const hit = this.sectors.get(code);
    if (hit && Date.now() - hit.at < 30_000) return hit.rows;
    let p = this.sectorsBusy.get(code);
    if (!p) {
      p = (async () => {
        const all: Record<string, string>[] = [];
        for (const q of qs) {
          const r = await this.client.get('inquire_index_category_price', { FID_COND_MRKT_DIV_CODE: 'U', FID_INPUT_ISCD: code, FID_COND_SCR_DIV_CODE: '20214', FID_MRKT_CLS_CODE: q.mk, FID_BLNG_CLS_CODE: q.blng });
          all.push(...rowsOf(r.output2));
        }
        const rows = sectorRowsOf(code, all);
        this.sectors.set(code, { at: Date.now(), rows });
        return rows;
      })()
        .catch((e) => {
          if (hit?.rows.length) return hit.rows;
          throw e;
        })
        .finally(() => this.sectorsBusy.delete(code));
      this.sectorsBusy.set(code, p);
    }
    return p;
  }

  /** [2026-11-30] breadth recorded per domestic index (memory + disk); the newest trading day KIS reported (KST yyyymmdd) */
  private brd = new Map<string, { st: Breadth; savedAt: number }>();
  private brdTradeDate = '';
  private brdAt = new Map<string, number>();
  private countsOf(o: Record<string, string>): BreadthCount {
    return { up: num(o.ascn_issu_cnt) || 0, down: num(o.down_issu_cnt) || 0, flat: num(o.stnr_issu_cnt) || 0, upLimit: num(o.uplm_issu_cnt) || 0, downLimit: num(o.lslm_issu_cnt) || 0 };
  }
  private brdOf(code: string): { st: Breadth; savedAt: number } {
    let b = this.brd.get(code);
    if (!b) {
      const d = this.disk?.get<Breadth>(`${this.client.env}_brd_${code}`);
      const ok = d && typeof d.date === 'string' && Array.isArray(d.minutes) && Array.isArray(d.days);
      b = { st: ok ? d : { date: '', minutes: [], days: [] }, savedAt: Date.now() };
      this.brd.set(code, b);
    }
    return b;
  }
  private noteBreadth(code: string, c: MarketSample): void {
    if (!this.brdTradeDate) return;
    const b = this.brdOf(code);
    if (!noteBreadthSample(b.st, Date.now(), c, this.brdTradeDate)) return;
    if (Date.now() - b.savedAt >= 30_000) (b.savedAt = Date.now()), this.disk?.put(`${this.client.env}_brd_${code}`, b.st);
  }
  /** [2026-11-30] the stocks at a new high / low (two ranking calls), every 60 s per index */
  private hlAt = new Map<string, number>();
  private hl = new Map<string, HighLow>();
  private async highLow(code: string): Promise<void> {
    if (Date.now() - (this.hlAt.get(code) || 0) < 60_000) return;
    this.hlAt.set(code, Date.now());
    const ask = async (low: boolean) => {
      const r = await this.client.get('near_new_highlow', {
        FID_APLY_RANG_VOL: '1',
        FID_COND_MRKT_DIV_CODE: 'J',
        FID_COND_SCR_DIV_CODE: '20187',
        FID_DIV_CLS_CODE: '0',
        FID_INPUT_CNT_1: '0',
        FID_INPUT_CNT_2: '0',
        FID_PRC_CLS_CODE: low ? '1' : '0',
        FID_INPUT_ISCD: code,
        FID_TRGT_CLS_CODE: '0',
        FID_TRGT_EXLS_CLS_CODE: '0',
        FID_APLY_RANG_PRC_1: '',
        FID_APLY_RANG_PRC_2: '',
      });
      return highLowRowsOf(rowsOf(r.output), low);
    };
    const highs = await ask(false);
    const lows = await ask(true);
    this.hl.set(code, { highs, lows, at: Date.now() });
    this.noteBreadth(code, { newHigh: Math.min(HIGHLOW_CAP, highs.length), newLow: Math.min(HIGHLOW_CAP, lows.length) });
  }
  async indexBreadth(code: string): Promise<Breadth> {
    if (!(code in INDEX_INV_MARKET)) throw new Error(`등락 종목 수가 없는 지수: ${code}`);
    const b = this.brdOf(code);
    if (Date.now() - (this.brdAt.get(code) || 0) >= 20_000) {
      this.brdAt.set(code, Date.now());
      try {
        const r = await this.client.get('inquire_index_daily_price', { FID_PERIOD_DIV_CODE: 'D', FID_COND_MRKT_DIV_CODE: 'U', FID_INPUT_ISCD: code, FID_INPUT_DATE_1: ymd(kstNow()) });
        const newest = rowsOf(r.output2).reduce((m, x) => (/^\d{8}$/.test(x.stck_bsop_date || '') && x.stck_bsop_date > m ? x.stck_bsop_date : m), '');
        if (newest) this.brdTradeDate = newest;
        this.noteBreadth(code, this.countsOf(objOf(r.output1)));
      } catch (e) {
        if (!b.st.days.length) throw e;
      }
    }
    try {
      await this.highLow(code);
    } catch {
      // the counts still come; the lists stay as they were
    }
    return { date: b.st.date, minutes: [...b.st.minutes], days: [...b.st.days], highLow: this.hl.get(code) };
  }

  async info(code: string): Promise<InfoField[]> {
    const r = await this.client.get('search_stock_info', { PRDT_TYPE_CD: '300', PDNO: code });
    const o = objOf(r.output);
    const fields = [
      'prdt_abrv_name', 'prdt_eng_abrv_name', 'mket_id_cd', 'scty_grp_id_cd', 'std_idst_clsf_cd_name', 'idx_bztp_lcls_cd_name', 'idx_bztp_mcls_cd_name',
      'idx_bztp_scls_cd_name', 'scts_mket_lstg_dt', 'kosdaq_mket_lstg_dt', 'lstg_stqt', 'cpta', 'papr', 'setl_mmdd', 'kospi200_item_yn', 'tr_stop_yn',
      'admn_item_yn', 'etf_dvsn_cd', 'bfdy_clpr', 'thdt_clpr', 'cptt_trad_tr_psbl_yn', 'std_pdno',
    ];
    return fields
      .filter((f) => o[f] !== undefined && String(o[f]).trim() !== '')
      .map((f) => ({ label: fieldLabel('search_stock_info', f), value: String(o[f]).trim() }));
  }

  /** market code of a watchlist row now: NX for NXT symbols while KRX is closed (real server), else J */
  private watchMarket(code: string, now = Date.now()): 'J' | 'NX' {
    if (this.client.env !== 'real' || !this.nxtHint(code)) return 'J';
    if ((this.nxSkip.get(code) || 0) > now) return 'J';
    return nxtOnlyHours(hms(new Date(now + KST)).slice(0, 4)) ? 'NX' : 'J';
  }

  async multi(codes: string[]) {
    const out: WatchRow[] = [];
    // (Codex volume review 6) a rate limit / network error of this refresh: no more optional UN totals calls in its later chunks
    let unStop = false;
    const stopsUn = (e: unknown) => !(e instanceof KisError) || e.code === 'EGW00201';
    for (let i = 0; i < codes.length; i += 30) {
      const chunk = codes.slice(i, i + 30);
      const now = Date.now();
      const nx = new Set(chunk.filter((c) => this.watchMarket(c, now) === 'NX'));
      // [2026-12-20] NXT symbols of the real server: integrated (UN) day totals, as the daily chart
      const un = new Set(this.client.env === 'real' ? chunk.filter((c) => this.nxtHint(c) === true) : []);
      // (Codex volume review 2) NXT-only hours with every NXT symbol of the chunk on its KRX minute (nxSkip): the J rows + UN day
      // totals below, as in a mixed chunk - never the whole UN row (its price is not the J one the same symbol shows elsewhere)
      const nxtTime = nxtOnlyHours(hms(new Date(now + KST)).slice(0, 4));
      if (!nx.size && !(nxtTime && un.size)) {
        let got = new Map<string, WatchRow>();
        let unOk = false;
        if (un.size) {
          try {
            const r = await this.client.get('intstock_multprice', multPriceParams(chunk, (c) => (un.has(c) ? 'UN' : 'J')));
            // an NXT symbol without a UN price is asked with J; the other symbols' rows are J rows already
            got = new Map(toWatchRows(rowsOf(r.output)).filter((x) => !un.has(x.code) || x.price > 0).map((x) => [x.code, x]));
            unOk = true;
          } catch (e) {
            // UN not served (a KIS error) -> J below. (Codex volume review 1) a rate limit (EGW00201 - the client already waited
            // and retried once) or a network error: no second call now - this refresh fails, the next poll tries again
            if (!(e instanceof KisError) || e.code === 'EGW00201') throw e;
          }
        }
        // (Codex volume review 5) after a UN answer only its NXT symbols without a UN price are asked again (J) - a non-NXT symbol was
        // asked with J already; no answer (UN failed / no NXT symbol) = the whole chunk on J
        const rest = unOk ? chunk.filter((c) => un.has(c) && !got.has(c)) : chunk;
        if (rest.length) {
          const r = await this.client.get('intstock_multprice', multPriceParams(rest));
          for (const x of toWatchRows(rowsOf(r.output))) got.set(x.code, x);
        }
        for (const c of chunk) {
          const x = got.get(c);
          if (x) out.push(x);
        }
        continue;
      }
      let rows: WatchRow[] = [];
      let failed = false;
      let limited = false;                           // (Codex volume review 3) rate limit / network error: no optional UN call now
      try {
        const r = await this.client.get('intstock_multprice', multPriceParams(chunk, (c) => (nx.has(c) ? 'NX' : 'J')));
        rows = toWatchRows(rowsOf(r.output));
      } catch (e) {
        if (!nx.size) throw e;                       // a J-only call (cooldown symbols): no second J call now, as a plain J call
        failed = true;
        limited = stopsUn(e);
        if (limited) unStop = true;
      }
      for (const x of rows) if (nx.has(x.code) && x.price > 0) this.nxLast.set(x.code, { row: x, at: now });
      // [2026-12-02] (user 2026-12-02: the watchlist went to 0 before 09:00 while the chart kept moving) a failed NX call (rate limit,
      // timeout) put every NXT symbol on KRX for a minute - before 09:00 that is yesterday's close with 0 change / volume. Now a failed
      // call keeps the last NX row of the symbol (this KST day, up to 10 minutes old) and asks NX again on the next poll
      if (failed) {
        for (const c of nx) {
          const last = this.nxLast.get(c);
          if (last && now - last.at <= 600_000 && Math.floor((last.at + KST) / 86400000) === Math.floor((now + KST) / 86400000)) rows.push({ ...last.row, at: last.at });
        }
      }
      const got = new Map(rows.map((x) => [x.code, x]));
      // an NXT symbol without an NX price (no row, or no trade on NXT yet): its KRX row, and KRX only for the next minute (not after a
      // failed call - that says nothing about the symbol)
      const bad = chunk.filter((c) => !(Number(got.get(c)?.price) > 0));
      // (Codex volume review 4) a J-only call (cooldown symbols) was the KRX request already: no second identical one
      if (bad.length && nx.size) {
        if (!failed) for (const c of bad) if (nx.has(c)) this.nxSkip.set(c, now + 60000);
        const r = await this.client.get('intstock_multprice', multPriceParams(chunk));
        const krx = new Map(toWatchRows(rowsOf(r.output)).map((x) => [x.code, x]));
        for (const c of bad) {
          const x = krx.get(c);
          if (x) got.set(c, x);
        }
      }
      // [2026-12-20] NXT-only hours: the price stays the NX one (latest NXT trade); the day totals are the integrated ones (UN), as
      // the daily chart - a failed UN call keeps the rows as they are
      // (Codex volume review 1) every NXT symbol of the chunk, also one on KRX for a minute (no NX price): its totals do not depend
      // on which other symbols share the chunk
      const tot = limited || unStop ? [] : [...un].filter((c) => got.has(c));
      if (tot.length) {
        try {
          const r = await this.client.get('intstock_multprice', multPriceParams(tot, () => 'UN'));
          for (const u of toWatchRows(rowsOf(r.output))) {
            const x = got.get(u.code);
            if (x && u.volume > 0) {
              const m = withDayTotals(x, u);
              got.set(u.code, m);
              // (Codex volume review 3) the kept NX row carries the UN totals too: a later failed NX call shows the same totals
              const last = this.nxLast.get(u.code);
              if (nx.has(u.code) && !x.at && last && last.at === now) this.nxLast.set(u.code, { row: m, at: now });
            }
          }
        } catch (e) {
          if (stopsUn(e)) unStop = true;                 // keep the NX / KRX rows
        }
      }
      for (const c of chunk) {
        const x = got.get(c);
        if (x) out.push(x);
      }
    }
    // [2026-12-23] (user 12-23: 정규장 종가 기준) KRX symbols (no NXT flag - their row is the J one) outside the regular session: the
    // regular close, not the 시간외 단일가 price the J row carries after 15:30 (one minute-chart call per symbol and phase, cached)
    if (await this.regPhase()) {
      for (let k = 0; k < out.length; k++) if (await this.krxOnly(out[k].code)) out[k] = await this.regularRow(out[k].code, out[k]);
    }
    return out;
  }

  /** [2026-12-23] (Copilot 12-23) the symbol's chart is a KRX (J) one - exactly the day chart's decision (periodMarket): the paper
   *  server is J only; on the real server isNxt (master flag false = no call, else the cached NXT lookup - an NXT symbol halted on
   *  NXT is charted with J too) */
  private async krxOnly(code: string): Promise<boolean> {
    return this.client.env !== 'real' || !(await this.isNxt(code));
  }

  async rank(req: RankReq) {
    if (req.type === 'volume' || req.type === 'amount') {
      const r = await this.client.get('volume_rank', {
        FID_COND_MRKT_DIV_CODE: 'J',
        FID_COND_SCR_DIV_CODE: '20171',
        FID_INPUT_ISCD: req.market,
        FID_DIV_CLS_CODE: '0',
        FID_BLNG_CLS_CODE: req.type === 'amount' ? '3' : '0',
        FID_TRGT_CLS_CODE: '111111111',
        FID_TRGT_EXLS_CLS_CODE: '0000000000',
        FID_INPUT_PRICE_1: '',
        FID_INPUT_PRICE_2: '',
        FID_VOL_CNT: '',
        FID_INPUT_DATE_1: '',
      });
      return toRankRows(rowsOf(r.output), 'vol_inrt');
    }
    if (req.type === 'cap') {
      const r = await this.client.get('market_cap', {
        fid_input_price_2: '',
        fid_cond_mrkt_div_code: 'J',
        fid_cond_scr_div_code: '20174',
        fid_div_cls_code: '0',
        fid_input_iscd: req.market,
        fid_trgt_cls_code: '0',
        fid_trgt_exls_cls_code: '0',
        fid_input_price_1: '',
        fid_vol_cnt: '',
      });
      return toRankRows(rowsOf(r.output), 'stck_avls');
    }
    const r = await this.client.get('fluctuation', {
      fid_rsfl_rate2: '',
      fid_cond_mrkt_div_code: 'J',
      fid_cond_scr_div_code: '20170',
      fid_input_iscd: req.market,
      fid_rank_sort_cls_code: req.type === 'rise' ? '0' : '1',
      fid_input_cnt_1: '0',
      fid_prc_cls_code: '0',
      fid_input_price_1: '',
      fid_input_price_2: '',
      fid_vol_cnt: '',
      fid_trgt_cls_code: '0',
      fid_trgt_exls_cls_code: '0',
      fid_div_cls_code: '0',
      fid_rsfl_rate1: '',
    });
    return toRankRows(rowsOf(r.output));
  }

  async index(code: string): Promise<IndexQuote> {
    const r = await this.client.get('inquire_index_price', { FID_COND_MRKT_DIV_CODE: 'U', FID_INPUT_ISCD: code });
    const o = objOf(r.output);
    if (code in INDEX_INV_MARKET) this.noteBreadth(code, this.countsOf(o));
    return {
      code,
      name: INDEXES.find((i) => i.code === code)?.name || code,
      value: num(o.bstp_nmix_prpr),
      change: signed(o.bstp_nmix_prdy_vrss, o.prdy_vrss_sign),
      changePct: num(o.bstp_nmix_prdy_ctrt),
      sign: o.prdy_vrss_sign,
      volume: num(o.acml_vol),
      amount: num(o.acml_tr_pbmn),
      open: num(o.bstp_nmix_oprc),
      high: num(o.bstp_nmix_hgpr),
      low: num(o.bstp_nmix_lwpr),
      up: num(o.ascn_issu_cnt),
      upLimit: num(o.uplm_issu_cnt),
      flat: num(o.stnr_issu_cnt),
      down: num(o.down_issu_cnt),
      downLimit: num(o.lslm_issu_cnt),
    };
  }

  /** [2026-11-26] E-Mini Nasdaq 100 futures index, delayed (해외지수분봉조회). One call: the quote and the newest ~100 one-minute bars */
  async nqFutures(): Promise<NqFutures> {
    const r = await this.client.get('inquire_time_indexchartprice', {
      FID_COND_MRKT_DIV_CODE: NQ_FUTURES.market,
      FID_INPUT_ISCD: NQ_FUTURES.code,
      FID_HOUR_CLS_CODE: '0',
      FID_PW_DATA_INCU_YN: 'Y',
    });
    return toNqFutures(objOf(r.output1), rowsOf(r.output2));
  }

  async news(code: string): Promise<NewsRow[]> {
    const r = await this.client.get('news_title', {
      FID_NEWS_OFER_ENTP_CODE: '',
      FID_COND_MRKT_CLS_CODE: '',
      FID_INPUT_ISCD: code,
      FID_TITL_CNTT: '',
      FID_INPUT_DATE_1: '',
      FID_INPUT_HOUR_1: '',
      FID_RANK_SORT_CLS_CODE: '',
      FID_INPUT_SRNO: '',
    });
    return rowsOf(r.output).map((o) => ({
      date: o.data_dt,
      time: o.data_tm,
      title: (o.hts_pbnt_titl_cntt || '').trim(),
      source: o.dorg || '',
      codes: [o.iscd1, o.iscd2, o.iscd3, o.iscd4, o.iscd5].filter(Boolean),
    }));
  }
}
