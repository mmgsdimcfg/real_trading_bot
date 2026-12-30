/*
 * Update log
 * - [2026-12-29] type=feat owner=claude - (user: 종목별 빈 틱 채우기 표시) a badge says what the fill of this symbol's holes is doing
 * - [2026-12-25] type=fix - 52주 (N일) 최고 / 최저 row: label "52주 고/저" (최고 / 최저 + dates in the title) - "52주 최고 / 최저"
 *   pushed the row onto two lines once a price had 6 digits (AutoBotH: also at 5); the header price 16px / change 11px (AutoBotH)
 * - [2026-12-25] type=feat - (user 2026-12-25, AutoBotHtsH 봇 차트) side panel: from the top of the view (the right column beside the
 *   symbol / indicator rows - was below them), 종목명 · 코드 · 현재가 in one line, 거래량 / 체결강도 and 52주 (N일) 최고 / 최저 in one
 *   row each, no 매도 / 매수 1호가 rows (the order book shows them); order book 5 levels (default) or 10 (saved); AutoBotHtsH only
 *   (its order window, window.hts.orderPlace - as PositionsView's 매도): a click on a price shows 매수 / 매도 on that row, a button
 *   opens the order window on that side and price ('hts-open-order' with the book's own code) - the order is entered and confirmed
 *   there, nothing is sent from here. (Antigravity review) a pick is side + price (obPickKey: an ask and a bid with the same price
 *   are two picks), 0 levels cannot be picked, a pick that leaves the shown book (depth change, book moved) is dropped
 * - [2026-12-01] type=feat - (user 2026-12-01: 청산 사유) hovering a buy / sell marker shows the trade (lib tradeTip): price × qty,
 *   method, exit reason ("VWAP 손절", a rule sell's condition) and P&L - the markers had no text
 * - [2026-11-23] type=fix - The chart shows every bar it gets whatever the bot's operating hours are (user 2026-11-23: displaying data
 *   is not a bot function) - the 운용 시간 = 정규장만 filter (regularOnly) is gone; the bot setting only governs trading
 * - [2026-11-06] type=feat - Chart tab (HTS-style): any symbol (watched symbols in a list, or any 6-digit code), tick / minute /
 *   daily / weekly / monthly bars with zoom (wheel) and pan (drag, double-click = back to the newest bars), the previous trading day
 *   shown before intraday bars, every indicator (MA, Bollinger, Ichimoku, VWAP / RSI, MACD, ADX, stochastic, Williams %R, MFI, OBV)
 *   with legends on a right price axis. Side panel: current price with change vs the previous close, day OHLC / volume, best ask/bid
 *   and 체결강도 from the tick file, 200-day high/low, the hovered bar's data window, an indicator signal summary, the bot's state
 *   for the symbol, and the latest trades. Reloads with every snapshot while the day is live. Read-only (SFTP via price:get)
 * - [2026-11-06] type=feat - Any code, not only watched symbols: bars come from the server's r016 `bars` when there is no file (daily
 *   history, KIS once the server adds it) and the side panel uses r016 `quote` when the server has it (KIS current price, change, day
 *   OHLC, 10-level order book, latest trades, 체결강도, upper/lower limit, 52-week high/low, PER/PBR, market cap, VI / halt). Today's
 *   daily/weekly/monthly candle is completed from the current price when the daily data has no row for today yet
 * - [2026-11-07] type=perf - Periodic refreshes are skipped while the window is hidden/minimized (server load rule); symbol or kind
 *   changes still load; a missing server KIS token (r016 quote token_not_ready) is shown as a plain notice
 * - [2026-11-07] type=feat - Past-day replay: tick/minute bars of the viewed day that start after the replay time are hidden
 *   (barsUpTo); trade markers come from the replay snapshot. Daily / weekly / monthly bars are not cut
 * - [2026-11-11] type=fix - Symbol list: a <select> with every watched symbol (+ recent codes) left of the code input, showing the
 *   current symbol (like the timeline picker) - the datalist only shows entries matching the typed text, so with a code in the box
 *   it listed just that one symbol
 * - [2026-11-11] type=feat - Side panel refresh: price / best ask-bid / strength / recent trades from the tick quote (every log poll,
 *   1-2 s in local mode) whenever it is at least as new as the KIS quote; KIS (now cached 4 s in market hours) keeps the 10-level book,
 *   day volume, limits and VI flags. The source line says "체결 기준 (틱) · 호가 HH:MM:SS KIS"
 * - [2026-11-18] type=perf - Chart, daily bars and KIS quote of a symbol seen before are shown at once from the renderer's memory
 *   (dataCache) and refreshed in the background (symbol / chart switch and tab revisit no longer start empty)
 * - [2026-11-18] type=feat - Tick / minute history: dragging (or zooming out) to the first bars loads the trading day before the
 *   oldest one shown (its warmDate) and puts it in front - one day per request, as far back as the server has data. Each day's
 *   answer is kept (dataCache + the main process's disk cache for past days), so panning back again does not ask the server
 * - [2026-11-18] type=feat - 년봉 (yearly bars from the daily history, which the server now extends back to 2018 with daily_backfill);
 *   the side panel's high / low uses the last 250 trading days (the history is no longer ~200 days)
 * - [2026-11-18] type=feat - Side panel: 시가 / 고가 / 저가 / 매도·매수 1호가 show their change vs the previous close next to the price
 *   (like 52주 최고 / 최저)
 * - [2026-11-18] type=feat - Korean price colours everywhere in the panel: every price is red above / blue below the previous close
 *   (시가 / 고가 / 저가 / 1호가 / 52주 / N일 최고·최저, data window 시고저종) and every % is red / blue by its own sign. The best
 *   ask / bid were coloured by side (ask blue, bid red) before
 * - [2026-11-18] type=feat - Data window: date + time (seconds) of the hovered bar and its change vs the previous day's close
 *   (intraday: the daily bar before that day; D/W/M: the previous bar), the price pane shows the same line at its top left
 * - [2026-11-19] type=perf - The symbol is kept in the store (chartCode): the tab comes back on it and prefetch.ts keeps its bars,
 *   daily side request and quote fresh meanwhile (same dataCache keys, chartPriceFetch) - a tab switch draws current data at once
 * - [2026-11-19] type=feat - Opens on the symbol another tab asked for (store chartRequest, e.g. a 선별 결과 chip of the 작업 tab)
 * - [2026-11-20] type=feat - 운용 시간 = 정규장만 (r001 ENABLE_NXT_SESSION off): tick / minute charts show 09:00 - 15:30 only (no NXT minutes)
 */

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { chartPriceFetch, quoteKey } from '../prefetch';
import { NxtMark } from '../components/NxtTag';
import { useStore } from '../store';
import { accountRow } from '../../../shared/accountHold';
import { PriceChart, IndicatorLines, barWhen, kstDayStart, refCloseAt } from '../components/PriceChart';
import { IndicatorToggles } from '../components/IndicatorToggles';
import { MIN_SIZES, TICK_SIZES, groupDaily, ymdEpoch, type Bar, type ChartKind, type MarketQuote, type PriceResponse } from '../../../shared/price';
import { fillPollMs, fillText, fillTitle } from '../../../shared/tickFill';
import { computeIndicators, OSCILLATORS, type IndicatorKey, type IndicatorSet } from '../../../shared/indicators';
import { condTitle, fmtInt, tradeTip } from '../lib';
import { barsUpTo } from '../../../shared/replay';
import { peek, put } from '../dataCache';
import { usePendingSymbols } from '../pendingSymbols';
import { botRunningOf } from '../../../shared/strategy';
import { fmtKstDateTime, fmtKstTime } from '../../../shared/time';

const KINDS: [ChartKind, string][] = [
  ['tick', '틱'],
  ['min', '분'],
  ['day', '일'],
  ['week', '주'],
  ['month', '월'],
  ['year', '년'],
];
const SUMMARY_KEYS: IndicatorKey[] = ['ma', 'bb', 'ichimoku', 'rsi', 'macd', 'adx', 'stoch', 'mfi'];
const RECENT_KEY = 'autoboth.chartRecent';
const NONE: Bar[] = [];

const loadRecent = (): string[] => {
  try {
    const v = JSON.parse(localStorage.getItem(RECENT_KEY) || '[]');
    return Array.isArray(v) ? v.filter((x) => typeof x === 'string').slice(0, 12) : [];
  } catch {
    return [];
  }
};
const saveRecent = (v: string[]) => {
  try {
    localStorage.setItem(RECENT_KEY, JSON.stringify(v.slice(0, 12)));
  } catch {
    /* storage unavailable */
  }
};

const ok = (v: number | undefined): v is number => v !== undefined && v === v && Number.isFinite(v);
const sign = (v: number) => (v > 0 ? '▲' : v < 0 ? '▼' : '');
const cls = (v: number | undefined) => (!ok(v) || v === 0 ? '' : v > 0 ? 'gain' : 'loss');
const pct = (a: number, b: number) => ((a - b) / b) * 100;
/** [2026-11-18] colour of a price vs the reference close (red above, blue below) */
const vsCls = (v: number | undefined, base: number | undefined) => (ok(v) && ok(base) ? cls(v - base) : '');
const signed = (v: number) => `${v > 0 ? '+' : ''}${v.toFixed(1)}`;

/** [2026-12-25] order book depth of the side panel: 5 (default) or 10 levels, saved */
export type ObDepth = 5 | 10;
export const OB_DEPTH_KEY = 'autoboth.chartObDepth';
export const loadObDepth = (): ObDepth => {
  try {
    return localStorage.getItem(OB_DEPTH_KEY) === '10' ? 10 : 5;
  } catch {
    return 5;
  }
};
export const saveObDepth = (d: ObDepth) => {
  try {
    localStorage.setItem(OB_DEPTH_KEY, String(d));
  } catch {
    /* not saved */
  }
};
/** [2026-12-25] the shown levels of an order book: asks highest first (the ask nearest the price at the bottom), bids from the best
 *  one, `depth` of each; max = the largest shown quantity (the bars' 100 %) */
export function obLevels(ob: Pick<NonNullable<MarketQuote['orderbook']>, 'asks' | 'bids'>, depth: number) {
  const asks = ob.asks.slice(0, depth).reverse();
  const bids = ob.bids.slice(0, depth);
  return { asks, bids, max: Math.max(1, ...asks.map((a) => a[1]), ...bids.map((b) => b[1])) };
}
/** [2026-12-25] the AutoBotHtsH order window is there (its preload exposes window.hts.orderPlace - AutoBotH has none): only then the
 *  order book offers 매수 / 매도 (the same test as PositionsView's 매도 button) */
export const htsOrderReady = (w: unknown = typeof window === 'undefined' ? undefined : window): boolean =>
  !!(w as { hts?: { orderPlace?: unknown } } | undefined)?.hts?.orderPlace;
/** [2026-12-25] the key of a pickable book price = side + price: an ask and a bid can show the same price (auction cross) and a
 *  refreshed book keeps the pick on that price, never on a row that now shows another one. A 0 / empty level cannot be picked */
export const obPickKey = (side: 'ask' | 'bid', p: number): string | null => (Number.isFinite(p) && p > 0 ? `${side}:${p}` : null);
/** [2026-12-25] the 'hts-open-order' detail of a book click: the book's own code, the side pressed and that price (none without a
 *  code or for a price <= 0 - the order window would put the current price in its place) */
export const bookOrderDetail = (code: string, side: 'buy' | 'sell', price: number) =>
  code && Number.isFinite(price) && price > 0 ? { code, side, price } : null;
/** [2026-11-18] " (+1.23%)" after a price: change vs the reference close (nothing when either is unknown) */
const VsPrev = ({ v, base }: { v: number | undefined; base: number | undefined }) =>
  ok(v) && ok(base) && base > 0 ? (
    <small className={cls(v - base)}>
      {' '}
      ({v >= base ? '+' : ''}
      {pct(v, base).toFixed(2)}%)
    </small>
  ) : null;

interface Signal {
  name: string;
  text: string;
  tone: 'up' | 'down' | 'flat';
}

/** plain-language state of each indicator at bar i */
function signals(S: IndicatorSet, bars: Bar[], i: number): Signal[] {
  const out: Signal[] = [];
  const c = bars[i]?.c;
  if (!ok(c)) return out;
  const v = (s: number[] | undefined, k = i) => s?.[k];
  if (S.ma) {
    const [m5, m20, m60, m120] = [5, 20, 60, 120].map((p) => v(S.ma![p]));
    if ([m5, m20, m60].every(ok)) {
      const up = m5! > m20! && m20! > m60! && (!ok(m120) || m60! > m120!);
      const dn = m5! < m20! && m20! < m60! && (!ok(m120) || m60! < m120!);
      out.push({ name: '이동평균', text: up ? '정배열' : dn ? '역배열' : `혼조 (종가 ${c >= m20! ? 'MA20 위' : 'MA20 아래'})`, tone: up ? 'up' : dn ? 'down' : 'flat' });
    }
  }
  if (S.bb) {
    const u = v(S.bb.upper);
    const l = v(S.bb.lower);
    if (ok(u) && ok(l) && u > l) {
      const b = ((c - l) / (u - l)) * 100;
      out.push({ name: '볼린저 %B', text: `${b.toFixed(0)}% ${b >= 100 ? '(상단 돌파)' : b <= 0 ? '(하단 이탈)' : b >= 80 ? '(상단 근접)' : b <= 20 ? '(하단 근접)' : ''}`, tone: b >= 80 ? 'up' : b <= 20 ? 'down' : 'flat' });
    }
  }
  if (S.ichimoku) {
    const a = v(S.ichimoku.senkouA);
    const b = v(S.ichimoku.senkouB);
    if (ok(a) && ok(b)) {
      const top = Math.max(a, b);
      const bot = Math.min(a, b);
      out.push({ name: '일목 구름', text: c > top ? '구름 위' : c < bot ? '구름 아래' : '구름 안', tone: c > top ? 'up' : c < bot ? 'down' : 'flat' });
    }
  }
  if (S.rsi) {
    const r = v(S.rsi.rsi);
    if (ok(r)) out.push({ name: 'RSI', text: `${r.toFixed(1)} ${r >= 70 ? '과매수' : r <= 30 ? '과매도' : ''}`, tone: r >= 70 ? 'up' : r <= 30 ? 'down' : 'flat' });
  }
  if (S.macd) {
    const m = v(S.macd.macd);
    const s = v(S.macd.signal);
    const pm = v(S.macd.macd, i - 1);
    const ps = v(S.macd.signal, i - 1);
    if (ok(m) && ok(s)) {
      const cross = ok(pm) && ok(ps) ? (pm <= ps && m > s ? ' · 골든크로스' : pm >= ps && m < s ? ' · 데드크로스' : '') : '';
      out.push({ name: 'MACD', text: `${m > s ? '시그널 위' : '시그널 아래'}${cross}`, tone: m > s ? 'up' : 'down' });
    }
  }
  if (S.adx) {
    const a = v(S.adx.adx);
    const p = v(S.adx.diPlus);
    const m = v(S.adx.diMinus);
    if (ok(a) && ok(p) && ok(m)) out.push({ name: 'ADX', text: `${a.toFixed(1)} ${a >= 25 ? '추세' : '비추세'} · ${p > m ? 'DI+ 우위' : 'DI- 우위'}`, tone: a >= 25 ? (p > m ? 'up' : 'down') : 'flat' });
  }
  if (S.stoch) {
    const k = v(S.stoch.k);
    if (ok(k)) out.push({ name: '스토캐스틱', text: `%K ${k.toFixed(1)} ${k >= 80 ? '과열' : k <= 20 ? '침체' : ''}`, tone: k >= 80 ? 'up' : k <= 20 ? 'down' : 'flat' });
  }
  if (S.mfi) {
    const m = v(S.mfi);
    if (ok(m)) out.push({ name: 'MFI', text: `${m.toFixed(1)} ${m >= 80 ? '과매수' : m <= 20 ? '과매도' : ''}`, tone: m >= 80 ? 'up' : m <= 20 ? 'down' : 'flat' });
  }
  return out;
}

export function ChartView() {
  const snap = useStore((s) => s.snapshot);
  const status = useStore((s) => s.status);
  const conditions = useStore((s) => s.conditions);
  const selected = useStore((s) => s.selected);
  const select = useStore((s) => s.select);
  const timeline = useStore((s) => s.timeline);
  const prefs = useStore((s) => s.chartTab);
  const setPrefs = useStore((s) => s.setChartTab);

  const chartRequest = useStore((s) => s.chartRequest);
  const takeChartRequest = useStore((s) => s.takeChartRequest);
  const keptChart = useStore((s) => s.chartCode);
  const setChartCode = useStore((s) => s.setChartCode);
  // [2026-11-19] back on the symbol shown before (same day), unless another tab asked for one
  const first = chartRequest || (keptChart && keptChart.day === (snap?.date || status.date) ? keptChart.code : '') || selected || '';

  const [code, setCode] = useState<string>(first);
  const [input, setInput] = useState(first);
  const [recent, setRecent] = useState<string[]>(loadRecent);
  const [data, setData] = useState<PriceResponse | null>(null);
  const [daily, setDaily] = useState<PriceResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [quoteRes, setQuoteRes] = useState<{ q: MarketQuote | null; unsupported?: boolean; error?: string } | null>(null);
  const [hover, setHover] = useState<number | null>(null);
  const [chartKey, setChartKey] = useState(0);
  const [obDepth, setObDepth] = useState<ObDepth>(loadObDepth);
  /** [2026-11-18] tick / minute bars of earlier days loaded while panning left (newest first) */
  const [older, setOlder] = useState<PriceResponse[]>([]);
  /** why no older day can be loaded (no more data / error); null = more may come */
  const [olderEnd, setOlderEnd] = useState<string | null>(null);
  const [olderBusy, setOlderBusy] = useState(false);
  const olderBusyRef = useRef(false);
  const seq = useRef(0);
  const areaRef = useRef<HTMLDivElement>(null);
  const [areaH, setAreaH] = useState(600);

  useEffect(() => {
    const el = areaRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setAreaH(el.clientHeight));
    ro.observe(el);
    setAreaH(el.clientHeight);
    return () => ro.disconnect();
  }, []);

  // default symbol: the one selected elsewhere, else the first watched symbol
  useEffect(() => {
    if (!code && (selected || snap?.symbols[0]?.code)) {
      const c = selected || snap!.symbols[0].code;
      setCode(c);
      setInput(c);
    }
  }, [selected, snap, code]);

  const day = snap?.date || status.date;
  // [2026-11-12] another day: the symbol of the old day is dropped - the default-symbol effect picks the new day's first symbol
  const dayRef = useRef(status.date);
  useEffect(() => {
    if (dayRef.current && status.date && dayRef.current !== status.date) {
      setCode('');
      setInput('');
      setData(null);
      setDaily(null);
      setQuoteRes(null);
    }
    dayRef.current = status.date;
  }, [status.date]);
  const n = prefs.kind === 'tick' ? prefs.tickN : prefs.minN;
  const intraday = prefs.kind === 'tick' || prefs.kind === 'min';
  const live = status.live ? snap?.generatedAt : 0;
  // NXT symbol (day's WATCH line): minute charts also get the combined minutes of the hours KRX is closed
  const isNxt = !!snap?.symbols.find((s) => s.code === code)?.nxt;
  const nxtRef = useRef(isNxt);
  nxtRef.current = isNxt;
  const key = `${day}/${code}/${prefs.kind}/${n}/${isNxt ? 'x' : ''}`;
  const lastKey = useRef('');
  // [2026-11-19] the background fetch follows this symbol while other tabs are open
  useEffect(() => {
    if (day && /^[0-9A-Z]{6}$/.test(code)) setChartCode(day, code);
  }, [day, code]); // eslint-disable-line react-hooks/exhaustive-deps

  const [fillTick, setFillTick] = useState(0);
  // [2026-12-29] today's missed ranges are being filled from KIS: ask again (the day may be stopped, so no snapshot does)
  useEffect(() => {
    const ms = fillPollMs(data?.fill);
    if (ms === null) return;
    const t = setTimeout(() => setFillTick((n) => n + 1), ms);
    return () => clearTimeout(t);
  }, [data]);
  useEffect(() => {
    if (!code || !day || !/^[0-9A-Z]{6}$/.test(code)) return;
    const changed = lastKey.current !== key;
    // periodic refresh (new log poll) while the window is minimized/hidden: skip - every refresh starts Python on the server
    // (bars / quote, maybe KIS calls). A symbol/kind change still loads; the next poll after the window is shown refreshes.
    if (!changed && document.hidden) return;
    const my = ++seq.current;
    lastKey.current = key;
    // [2026-11-18] kept answers of this symbol / chart (dataCache): drawn at once on a switch, refreshed below
    const fx = chartPriceFetch(day, code, prefs, nxtRef.current);
    const kMain = fx.main.key;
    const kDay = fx.dayKey;
    const kQuote = quoteKey(code);
    if (changed) {
      setOlder([]);
      setOlderEnd(null);
      const keptMain = peek<PriceResponse>(kMain);
      const keptDay = prefs.kind === 'day' ? keptMain : peek<PriceResponse>(kDay);
      setLoading(!keptMain);
      setHover(null);
      setChartKey((k) => k + 1);
      setData(keptMain || null);
      setDaily(keptDay || null);
      const keptQ = peek<MarketQuote>(kQuote);
      setQuoteRes(keptQ ? { q: keptQ } : null);
    }
    void Promise.all([
      window.api.getPrice({ ...fx.main.req, fill: true }),
      fx.day ? window.api.getPrice(fx.day.req) : null,
      window.api.getQuote(code),
    ]).then(([r, d, q]) => {
      if (r.ok) put(kMain, r);
      if (d?.ok) put(kDay, d);
      if (q.ok && q.data) put(kQuote, q.data);
      if (my !== seq.current) return;
      if (q.ok && q.data) setQuoteRes({ q: q.data });
      else if (q.unsupported) setQuoteRes({ q: null, unsupported: true });
      else if ((changed && !peek(kQuote)) || !quoteRes?.q) setQuoteRes({ q: null, error: q.error });
      setLoading(false);
      if (r.ok || ((changed || r.filling) && !peek(kMain))) setData(r);
      if (prefs.kind === 'day') {
        if (r.ok || (changed && !peek(kMain))) setDaily(r);
      } else if (d && (d.ok || (changed && !peek(kDay)))) setDaily(d);
    });
  }, [key, live, status.conn, fillTick]); // eslint-disable-line react-hooks/exhaustive-deps

  // shown bars: intraday = [earlier days loaded while panning] + previous day + the day (HTS style), else as returned.
  // A loaded earlier day replaces the (maybe partial) warm-up bars of the day after it; the oldest one's warm-up stays in front
  const oldest = older.length ? older[older.length - 1] : data?.ok ? data : null;
  const olderBars = useMemo(() => older.slice().reverse().flatMap((r) => r.bars), [older]);
  const prevDay = intraday && prefs.prevDay && oldest?.ok ? oldest.warm || NONE : NONE;
  const isToday = !!day && day === status.serverDate;
  const q = quoteRes?.q && quoteRes.q.code === code ? quoteRes.q : null;
  const dayT0 = day ? ymdEpoch(day) : 0;
  /** today's daily candle from the KIS quote when the daily data has no row for today yet */
  const quoteBar: Bar | null =
    isToday && q && q.open && q.high && q.low && q.price ? { t: dayT0, o: q.open, h: q.high, l: q.low, c: q.price, v: q.volume || 0 } : null;
  const replayCursor = snap?.replay?.cursor ?? null;
  const bars = useMemo<Bar[]>(() => {
    if (!data?.ok) return [];
    if (!intraday && quoteBar) {
      // daily bars of the side request (or the chart itself on 'day') + today's candle, regrouped for week / month
      const src = prefs.kind === 'day' ? data.bars : daily?.ok ? daily.bars : null;
      if (src && !src.some((b) => b.t === dayT0)) {
        const plus = [...src.filter((b) => b.t < dayT0), quoteBar];
        return groupDaily(plus, prefs.kind);
      }
    }
    // [2026-11-23] every bar, whatever the bot's operating hours (the chart is a display of data, not a bot function)
    return [...prevDay, ...(intraday ? olderBars : NONE), ...barsUpTo(data.bars, replayCursor, intraday)];
  }, [data, daily, olderBars, prevDay, prefs.kind, quoteBar?.c, quoteBar?.h, quoteBar?.l, quoteBar?.v, replayCursor]); // eslint-disable-line react-hooks/exhaustive-deps
  const warm = prevDay.length ? NONE : oldest?.warm;
  const warmBot = prevDay.length ? NONE : oldest?.warmBot;

  /** [2026-11-18] load the trading day before the oldest shown one (tick / minute); kept answers come from dataCache */
  const loadOlder = () => {
    if (!intraday || olderBusyRef.current || olderEnd || !oldest?.ok || !code) return;
    const d = oldest.warmDate;
    if (!d) {
      setOlderEnd('더 이전 데이터 없음');
      return;
    }
    const kOld = `price:ch/${d}/${code}/${prefs.kind}/${n}/${isNxt ? 'x' : ''}/w`;
    const add = (r: PriceResponse) => {
      if (r.ok && r.bars.length) setOlder((o) => [...o, r]);
      else if (r.ok) setOlder((o) => [...o, { ...r, bars: [] }]); // an empty day: keep going from its warmDate
      else setOlderEnd(`${d.slice(4, 6)}-${d.slice(6)} 이전 불러오기 실패: ${r.error || ''}`);
    };
    const kept = peek<PriceResponse>(kOld);
    if (kept) return add(kept);
    const my = seq.current;
    olderBusyRef.current = true;
    setOlderBusy(true);
    void window.api
      .getPrice({ date: d, code, kind: prefs.kind, n, warmup: true, nxt: isNxt })
      .then((r) => {
        if (r.ok) put(kOld, r);
        if (my === seq.current) add(r);
      })
      .catch((e) => my === seq.current && setOlderEnd(String(e?.message || e)))
      .finally(() => {
        olderBusyRef.current = false;
        setOlderBusy(false);
      });
  };

  // indicators for the side panel (summary keys + the chart's)
  const allKeys = useMemo(() => [...new Set([...SUMMARY_KEYS, ...prefs.ind])].filter((k) => k !== 'vwap' || intraday), [prefs.ind, intraday]);
  const S = useMemo(() => computeIndicators(bars, allKeys, { warm, warmBot }, undefined, intraday), [bars, allKeys, warm, warmBot, intraday]);
  const shownS = useMemo(() => Object.fromEntries(Object.entries(S).filter(([k]) => prefs.ind.includes(k as IndicatorKey))) as IndicatorSet, [S, prefs.ind]);

  // header numbers from the daily bars (day bar = viewed day, previous close = the bar before it)
  const dayT = day ? ymdEpoch(day) : 0;
  const dBars = daily?.ok ? daily.bars : [];
  const di = dBars.findIndex((b) => b.t === dayT);
  const dayBar = di >= 0 ? dBars[di] : undefined;
  const prevClose = di > 0 ? dBars[di - 1].c : dBars.length && dBars[dBars.length - 1].t < dayT ? dBars[dBars.length - 1].c : undefined;
  const quote = data?.ok ? data.quote : undefined;
  const lastBar = bars[bars.length - 1];
  const useQ = isToday && q ? q : null;
  // [2026-11-11] the tick file (collector, read with every log poll) is fresher than the KIS quote (cached 4 s in market hours):
  // price, best ask/bid, strength and the recent trades come from the ticks whenever today's tick quote is at least as new as the
  // KIS answer. KIS keeps the 10-level book, day volume/amount, limits, VI flags, and is the fallback without a tick file
  const kisAt = useQ?.asof ? Date.parse(`${useQ.asof.slice(0, 19).replace(' ', 'T')}+09:00`) : NaN;
  const tickFirst = !!(isToday && quote && (Number.isNaN(kisAt) || quote.t >= kisAt - 1000));
  const price = (tickFirst ? quote!.price : useQ?.price) ?? quote?.price ?? useQ?.price ?? (intraday ? lastBar?.c : dayBar?.c) ?? lastBar?.c;
  const prevC = useQ?.prev_close ?? prevClose;
  const chg = ok(price) && ok(prevC) ? price - prevC : useQ?.change;
  const chgPct = ok(price) && ok(prevC) ? pct(price, prevC) : useQ?.change_pct;
  const dOpen = useQ?.open ?? dayBar?.o;
  const dHigh = useQ?.high ?? dayBar?.h;
  const dLow = useQ?.low ?? dayBar?.l;
  const dVol = useQ?.volume ?? quote?.volume ?? dayBar?.v;
  /** [2026-11-18] previous trading day's close for an intraday bar at t (daily bars; undefined = unknown) */
  const prevCloseOf = useCallback(
    (t: number): number | undefined => {
      const d0 = kstDayStart(t);
      let c: number | undefined;
      for (const b of dBars) {
        if (b.t >= d0) break;
        c = b.c;
      }
      // the viewed day itself: the quote's previous close (KIS) when the daily data has no earlier row
      return c ?? (d0 === dayT ? prevClose : undefined);
    },
    [dBars, dayT, prevClose],
  );
  // [2026-11-18] the daily history now reaches back to 2018 (server daily_backfill): high / low of the last 250 trading days
  const hlBars = dBars.slice(-250);
  const hi200 = hlBars.length ? Math.max(...hlBars.map((b) => b.h)) : undefined;
  const lo200 = hlBars.length ? Math.min(...hlBars.map((b) => b.l)) : undefined;
  const tickStrength = quote && quote.sellVol > 0 ? (quote.buyVol / quote.sellVol) * 100 : undefined;
  const strength = tickFirst ? (tickStrength ?? q?.strength) : (q?.strength ?? tickStrength);

  const sym = snap?.symbols.find((s) => s.code === code);
  /** [2026-12-30] the account's shares (live day): undefined = not known, null = none held */
  const acctRow = accountRow(snap, code);
  const name = sym?.name || q?.name || data?.name || '';
  const trades = timeline && timeline.code === code ? timeline.trades : [];
  const hi = hover ?? bars.length - 1;
  const hb = bars[hi];
  const hbRef = hb ? refCloseAt(bars, hi, intraday, warm || NONE, prevCloseOf) : undefined;
  const sigs = useMemo(() => signals(S, bars, bars.length - 1), [S, bars]);

  const nOsc = OSCILLATORS.filter((k) => prefs.ind.includes(k)).length;
  const oscH = Math.max(60, Math.min(110, Math.floor((areaH * 0.45) / Math.max(1, nOsc)) - 8));

  const choose = (raw: string) => {
    const m = /^\s*([0-9A-Z]{6})/i.exec(raw) || /\(([0-9A-Z]{6})\)/.exec(raw);
    const byName = !m && [...(snap?.symbols || []), ...pending].find((s) => s.name && raw.trim() && s.name.includes(raw.trim()));
    const c = m ? m[1].toUpperCase() : byName ? byName.code : '';
    if (!c) return;
    setCode(c);
    setInput(c);
    const r = [c, ...recent.filter((x) => x !== c)].slice(0, 12);
    setRecent(r);
    saveRecent(r);
    if (snap?.symbols.some((s) => s.code === c)) select(c); // loads the day's trades for the markers
  };

  // [2026-11-19] a symbol asked for by another tab (openChart): shown once, kept in the recent list
  useEffect(() => {
    if (!chartRequest) return;
    choose(chartRequest);
    takeChartRequest();
  }, [chartRequest]); // eslint-disable-line react-hooks/exhaustive-deps

  // [2026-12-28] before r003 starts the day's log names no symbol: the list offers the methods' targets
  const control = useStore((s) => s.control);
  const pending = usePendingSymbols(control.targets, botRunningOf(control));
  const symbolOptions = useMemo(() => {
    const seen = new Set<string>();
    const out: { code: string; label: string }[] = [];
    for (const s of snap?.symbols || []) if (!seen.has(s.code)) (seen.add(s.code), out.push({ code: s.code, label: `${s.code} ${s.name}${s.nxt ? ' [NXT]' : ''}${s.position ? ' (보유)' : ''}` }));
    for (const s of pending) if (!seen.has(s.code)) (seen.add(s.code), out.push({ code: s.code, label: `${s.code} ${s.name} (봇 시작 전)`.replace(/ +/g, ' ') }));
    for (const c of recent) if (!seen.has(c)) (seen.add(c), out.push({ code: c, label: `${c} (최근)` }));
    return out;
  }, [snap, recent, pending]);

  return (
    <div className="chartview">
      {/* [2026-12-25] (user) the side panel runs from the top: the toolbar rows and the chart share the left column */}
      <div className="chartview-main">
        <div className="toolbar">
          {/* today's watched symbols (+ recent codes) like the timeline picker; it shows the current symbol when it is one of them.
              The code input next to it takes any 6-digit code (the datalist only offers entries matching the typed text) */}
          <select className="picker sym-select" value={symbolOptions.some((o) => o.code === code) ? code : ''} title="감시 종목 / 최근 본 종목" onChange={(e) => e.target.value && choose(e.target.value)}>
            <option value="">감시 종목 선택…</option>
            {symbolOptions.map((o) => (
              <option key={o.code} value={o.code}>
                {o.label}
              </option>
            ))}
          </select>
          <input
            className="sym-input"
            list="chart-symbols"
            value={input}
            placeholder="종목 코드 또는 이름"
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && choose(input)}
            onBlur={() => input !== code && choose(input)}
          />
          <datalist id="chart-symbols">
            {symbolOptions.map((o) => (
              <option key={o.code} value={o.code}>
                {o.label}
              </option>
            ))}
          </datalist>

          <span className="sym-name">
            {name} {(sym?.nxt || data?.nxt === true) && <NxtMark />}
          </span>
          <div className="seg">
            {KINDS.map(([k, label]) => (
              <button key={k} className={prefs.kind === k ? 'on' : ''} onClick={() => setPrefs({ kind: k })}>
                {label}
              </button>
            ))}
          </div>
          {prefs.kind === 'tick' && (
            <select value={prefs.tickN} onChange={(e) => setPrefs({ tickN: Number(e.target.value) })}>
              {TICK_SIZES.map((v) => (
                <option key={v} value={v}>
                  {v}틱
                </option>
              ))}
            </select>
          )}
          {prefs.kind === 'min' && (
            <select value={prefs.minN} onChange={(e) => setPrefs({ minN: Number(e.target.value) })}>
              {MIN_SIZES.map((v) => (
                <option key={v} value={v}>
                  {v}분
                </option>
              ))}
            </select>
          )}
          {intraday && (
            <label className="check" title="분봉·틱봉 앞에 전일 봉을 이어 붙여 보여 줍니다 (HTS처럼). 끄면 당일만 보이고 지표는 봇과 같은 예열(전일 마지막 180분)로 계산합니다.">
              <input type="checkbox" checked={prefs.prevDay} onChange={(e) => setPrefs({ prevDay: e.target.checked })} /> 전일 포함
            </label>
          )}
          <button className="mini" onClick={() => setChartKey((k) => k + 1)} title="확대·이동을 처음 상태로 (차트 더블클릭과 같음)">
            화면 초기화
          </button>
          {data?.fill && (
            <span className={`fill-badge ${data.fill.state}`} title={fillTitle(data.fill)}>
              {fillText(data.fill)}
            </span>
          )}
          <span className="muted small">
            {loading
              ? '불러오는 중…'
              : data?.ok
                ? `${bars.length.toLocaleString()}봉${older.length ? ` (이전 ${older.length}일 포함)` : ''}${olderBusy ? ' · 이전 날짜 불러오는 중…' : olderEnd && intraday ? ` · ${olderEnd}` : ''}${data.note ? ` · ${data.note}` : ''} · 휠 확대/축소 · 끌어서 이동${intraday ? '(왼쪽 끝 = 이전 날짜)' : ''} · Ctrl+끌기 구간 확대`
                : ''}
          </span>
        </div>
        <div className="toolbar ind-bar">
          <IndicatorToggles value={prefs.ind} onChange={(ind) => setPrefs({ ind })} kind={prefs.kind} />
        </div>
        <div className="chartview-body">
          <div className="chart-area" ref={areaRef}>
            {!code && <div className="empty">종목 코드를 입력하세요.</div>}
            {data && !data.ok && <div className="empty">{data.error}</div>}
            {data?.ok && bars.length > 0 && (
              <PriceChart
                key={`${chartKey}/${key}`}
                drawKey={code}
                bars={bars}
                warm={warm}
                warmBot={warmBot}
                kind={prefs.kind}
                n={n}
                indicators={prefs.ind.filter((k) => k !== 'vwap' || intraday)}
                trades={trades}
                tradeTip={(t) => tradeTip(t, useStore.getState().conditions)}
                buyPrice={acctRow === undefined ? sym?.position?.buyPrice : acctRow?.avg}
                date={day}
                mode="index"
                axis="right"
                left={8}
                right={72}
                height={Math.max(300, areaH - 4)}
                oscHeight={oscH}
                interactive
                tooltip={false}
                onHover={setHover}
                prevCloseOf={prevCloseOf}
                onNeedOlder={intraday ? loadOlder : undefined}
              />
            )}
          </div>
        </div>
      </div>
      <aside className="chart-side">
        <section className="quote">
          {/* [2026-12-25] (user) 종목명 · 종목코드 · 현재가 in one line (a long name is cut, the price stays whole) */}
          <div className="cv-qhead">
            <span className="q-name" title={`${name || code} ${code}`}>
              <b>{name || code}</b> <span className="muted mono">{code}</span>
            </span>
            <span className={`q-price ${cls(chg)}`}>
              {fmtInt(price)}
              {ok(chg) && (
                <span className="q-chg">
                  {sign(chg)} {fmtInt(Math.abs(chg))} ({chg >= 0 ? '+' : ''}
                  {ok(chgPct) ? chgPct.toFixed(2) : '-'}%)
                </span>
              )}
            </span>
          </div>
          <div className="muted small">
            {tickFirst && quote
              ? `${fmtKstTime(quote.t)} 체결 기준 (틱)${useQ?.orderbook?.asof ? ` · 호가 ${useQ.orderbook.asof.slice(-8)} KIS` : ''}`
              : useQ
                ? `${useQ.asof ? useQ.asof.slice(11, 19) : ''} KIS 현재가`
              : quote
                ? `${fmtKstTime(quote.t)} 체결 기준`
                : dayBar
                  ? `${day.slice(4, 6)}-${day.slice(6)} 일봉 기준`
                  : ''}{' '}
            · 서버 KST
            {q?.vi && <b className="q-flag">VI</b>}
            {q?.halted && <b className="q-flag">거래정지</b>}
          </div>
          <div className="q-grid">
            <span>전일 종가</span>
            <b>{fmtInt(prevC)}</b>
            <span>시가</span>
            <b className={cls(ok(dOpen) && ok(prevC) ? dOpen - prevC : undefined)}>
              {fmtInt(dOpen)}
              <VsPrev v={dOpen} base={prevC} />
            </b>
            <span>고가</span>
            <b className={cls(ok(dHigh) && ok(prevC) ? dHigh - prevC : undefined)}>
              {fmtInt(dHigh)}
              <VsPrev v={dHigh} base={prevC} />
            </b>
            <span>저가</span>
            <b className={cls(ok(dLow) && ok(prevC) ? dLow - prevC : undefined)}>
              {fmtInt(dLow)}
              <VsPrev v={dLow} base={prevC} />
            </b>
            {/* [2026-12-25] (user) 거래량 / 체결강도 in one row */}
            <div className="q-wide">
              <span>{ok(strength) ? '거래량 / 체결강도' : '거래량'}</span>
              <b>
                {fmtInt(dVol)}
                {ok(strength) && (
                  <>
                    {' / '}
                    <b
                      className={strength >= 100 ? 'gain' : 'loss'}
                      title={!tickFirst && q?.strength !== undefined ? 'KIS 체결강도' : '체결강도 = 매수 체결량 / 매도 체결량 × 100 (틱 파일의 체결 구분 기준)'}
                    >
                      {strength.toFixed(1)}%
                    </b>
                  </>
                )}
              </b>
            </div>
            {useQ?.amount ? (
              <>
                <span>거래대금</span>
                <b>{fmtInt(useQ.amount / 1e8)}억</b>
              </>
            ) : null}
            {q?.upper_limit ? (
              <>
                <span>상한가 / 하한가</span>
                <b>
                  <span className="gain">{fmtInt(q.upper_limit)}</span> / <span className="loss">{fmtInt(q.lower_limit)}</span>
                </b>
              </>
            ) : null}
            {/* [2026-12-25] (user) 52주 (N일) 최고 / 최저 in one row; the % = the current price vs each. Label "고/저" (최고 / 최저 + dates in
                its title) so the row stays one line at 6-7 digit prices too (.q-wide: the label gives way, never the values) */}
            {q?.w52_high ? (
              <div className="q-wide">
                <span title={`52주 최고 ${q.w52_high_date || '-'} · 최저 ${q.w52_low_date || '-'}`}>52주 고/저</span>
                <b>
                  <b className={vsCls(q.w52_high, prevC)}>{fmtInt(q.w52_high)}</b>
                  {ok(price) ? <small className={cls(pct(price, q.w52_high))}> ({pct(price, q.w52_high).toFixed(1)}%)</small> : null}
                  {' / '}
                  <b className={vsCls(q.w52_low, prevC)}>{fmtInt(q.w52_low)}</b>
                  {ok(price) && q.w52_low ? <small className={cls(pct(price, q.w52_low))}> ({signed(pct(price, q.w52_low))}%)</small> : null}
                </b>
              </div>
            ) : (
              <div className="q-wide">
                <span title={`${hlBars.length}일 최고 / 최저 (서버 일봉 데이터 기준, 최근 250거래일)`}>{hlBars.length}일 고/저</span>
                <b>
                  <b className={vsCls(hi200, prevC)}>{fmtInt(hi200)}</b>
                  {ok(hi200) && ok(price) ? <small className={cls(pct(price, hi200))}> ({pct(price, hi200).toFixed(1)}%)</small> : null}
                  {' / '}
                  <b className={vsCls(lo200, prevC)}>{fmtInt(lo200)}</b>
                  {ok(lo200) && ok(price) ? <small className={cls(pct(price, lo200))}> ({signed(pct(price, lo200))}%)</small> : null}
                </b>
              </div>
            )}
            {q?.per !== undefined && (
              <>
                <span>PER / PBR</span>
                <b>
                  {q.per ?? '-'} / {q.pbr ?? '-'}
                </b>
              </>
            )}
            {q?.market_cap_eok ? (
              <>
                <span>시가총액</span>
                <b>{q.market_cap_eok >= 10000 ? `${(q.market_cap_eok / 10000).toFixed(1)}조` : `${fmtInt(q.market_cap_eok)}억`}</b>
              </>
            ) : null}
          </div>
          {quoteRes?.unsupported && (
            <p className="muted small q-note">
              현재가·호가·체결: 서버에 <code>quote</code> 명령이 추가되면 표시됩니다 (KIS 조회 요청서 docs/server_kis_market_data_request_20261106.md).
            </p>
          )}
          {quoteRes?.error && (
            <p className="muted small q-note">
              {/token file|token_not_ready/.test(quoteRes.error)
                ? '현재가: 서버의 KIS 토큰이 아직 없습니다 (봇 r003이 시작되면 생깁니다).'
                : `현재가 조회 실패: ${quoteRes.error}`}
            </p>
          )}
        </section>

        {q?.orderbook && (q.orderbook.asks.length > 0 || q.orderbook.bids.length > 0) && (
          <section className="orderbook">
            <h4 className="ob-head">
              호가 {q.orderbook.asof ? <span className="muted small">{q.orderbook.asof}</span> : null}
              <span className="seg ob-depth" title="호가 단계 (선택은 저장됨)">
                {([5, 10] as const).map((d) => (
                  <button
                    key={d}
                    type="button"
                    className={obDepth === d ? 'on' : ''}
                    onClick={() => {
                      setObDepth(d);
                      saveObDepth(d);
                    }}
                  >
                    {d}호가
                  </button>
                ))}
              </span>
            </h4>
            <OrderBook
              key={q.code}
              ob={q.orderbook}
              price={q.price}
              prevClose={prevC}
              depth={obDepth}
              onTrade={
                htsOrderReady()
                  ? (side, p) => {
                      const detail = bookOrderDetail(q.code, side, p);
                      if (detail) window.dispatchEvent(new CustomEvent('hts-open-order', { detail }));
                    }
                  : undefined
              }
            />
          </section>
        )}

        <section>
          <h4>데이터 창 {hover !== null ? '' : '(마지막 봉)'}</h4>
          {hb ? (
            <>
              <div className="mono small">{barWhen(hb, prefs.kind)}</div>
              <div className="pc-ohlc">
                <span>시 <b className={vsCls(hb.o, hbRef)}>{fmtInt(hb.o)}</b></span>
                <span>고 <b className={vsCls(hb.h, hbRef)}>{fmtInt(hb.h)}</b></span>
                <span>저 <b className={vsCls(hb.l, hbRef)}>{fmtInt(hb.l)}</b></span>
                <span>종 <b className={vsCls(hb.c, hbRef)}>{fmtInt(hb.c)}</b></span>
                <span>량 {fmtInt(hb.v)}</span>
                {ok(hbRef) && (
                  <span className={cls(hb.c - hbRef)} title={`${intraday || prefs.kind === 'day' ? '전일' : '직전 봉'} 종가 ${fmtInt(hbRef)} 대비`}>
                    {intraday || prefs.kind === 'day' ? '전일비' : '전봉비'} {hb.c >= hbRef ? '+' : ''}
                    {pct(hb.c, hbRef).toFixed(2)}%
                  </span>
                )}
              </div>
              <IndicatorLines S={shownS} i={hi} />
            </>
          ) : (
            <p className="muted small">-</p>
          )}
        </section>

        <section>
          <h4>지표 신호 ({KINDS.find((k) => k[0] === prefs.kind)?.[1]}봉 마지막)</h4>
          {sigs.length ? (
            <table className="sig">
              <tbody>
                {sigs.map((s) => (
                  <tr key={s.name}>
                    <td>{s.name}</td>
                    <td className={s.tone === 'up' ? 'gain' : s.tone === 'down' ? 'loss' : ''}>{s.text}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <p className="muted small">봉이 부족합니다.</p>
          )}
        </section>

        {sym && (
          <section>
            <h4>봇 상태 (오늘)</h4>
            <div className="q-grid">
              <span>감시</span>
              <b>{sym.watch}</b>
              <span>마지막 평가</span>
              <b>{sym.lastEval ? `${fmtKstTime(sym.lastEval.ts)} ${sym.lastEval.condKey === 'ORDER' ? '주문' : condTitle(conditions, 'buy', sym.lastEval.condKey)}` : '-'}</b>
              <span>보유</span>
              <b>{acctRow ? `${acctRow.qty}주 @ ${fmtInt(acctRow.avg)}` : sym.position ? `${sym.position.qty}주 @ ${fmtInt(sym.position.buyPrice)}` : '-'}</b>
            </div>
          </section>
        )}

        {q?.trades?.length && !(tickFirst && quote?.recent.length) ? (
          <section className="ticks">
            <h4>체결 내역 (KIS, 최근 {q.trades.length}건)</h4>
            <table className="grid compact">
              <tbody>
                {q.trades.map(([t, p, v, side], j) => (
                  <tr key={j} className="nohover">
                    <td className="mono">{t}</td>
                    <td className={`num ${ok(prevC) ? cls(p - prevC) : ''}`}>{fmtInt(p)}</td>
                    <td className={`num ${side === 'buy' ? 'gain' : side === 'sell' ? 'loss' : ''}`}>{fmtInt(v)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
        ) : quote ? (
          <section className="ticks">
            <h4>체결 내역 (최근 {quote.recent.length}건)</h4>
            <table className="grid compact">
              <tbody>
                {quote.recent.map((k, j) => (
                  <tr key={j} className="nohover">
                    <td className="mono">{fmtKstTime(k.t)}</td>
                    <td className={`num ${ok(prevC) ? cls(k.p - prevC) : ''}`}>{fmtInt(k.p)}</td>
                    <td className={`num ${k.s === 1 ? 'gain' : k.s === 5 ? 'loss' : ''}`}>{fmtInt(k.v)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
        ) : null}
      </aside>
    </div>
  );
}

/** [2026-12-25] 5 / 10-level order book (depth): asks (highest at the top) above bids, quantity bars (vs the largest shown level), the
 *  current price row marked. onTrade (AutoBotHtsH only): a click on a price shows 매수 / 매도 on that row (as the HTS current price
 *  window), a button reports the side and that price; a click outside the book / Esc / the price again hides them, and so does the
 *  price leaving the shown book (another depth, the book moved) - it does not come back by itself. Picks: obPickKey (side + price) */
export function OrderBook({
  ob,
  price,
  prevClose,
  depth,
  onTrade,
}: {
  ob: NonNullable<MarketQuote['orderbook']>;
  price: number;
  prevClose?: number;
  depth: number;
  onTrade?: (side: 'buy' | 'sell', price: number) => void;
}) {
  const [sel, setSel] = useState<string | null>(null);
  const ref = useRef<HTMLTableElement>(null);
  const { asks, bids, max } = obLevels(ob, depth);
  const keyOf = (side: 'ask' | 'bid', p: number) => (onTrade ? obPickKey(side, p) : null);
  const shown = [...asks.map(([p]) => keyOf('ask', p)), ...bids.map(([p]) => keyOf('bid', p))].filter(Boolean).join(' ');
  useEffect(() => {
    if (sel !== null && !shown.split(' ').includes(sel)) setSel(null);
  }, [sel, shown]);
  useEffect(() => {
    if (sel === null) return;
    const down = (e: MouseEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) setSel(null);
    };
    const key = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setSel(null);
    };
    document.addEventListener('mousedown', down, true);
    document.addEventListener('keydown', key);
    return () => {
      document.removeEventListener('mousedown', down, true);
      document.removeEventListener('keydown', key);
    };
  }, [sel]);
  const pc = (p: number) => (prevClose ? ((p - prevClose) / prevClose) * 100 : undefined);
  const row = (p: number, qty: number, side: 'ask' | 'bid', key: string) => {
    const d = pc(p);
    const k = keyOf(side, p);
    return (
      <tr key={key} className={`nohover ${p === price ? 'ob-cur' : ''}`}>
        <td className="ob-qty ob-ask">{side === 'ask' ? <><i style={{ width: `${(qty / max) * 100}%` }} /><span>{fmtInt(qty)}</span></> : null}</td>
        <td
          className={`ob-price ${d === undefined ? '' : d > 0 ? 'gain' : d < 0 ? 'loss' : ''}${k ? ' pick' : ''}${k && sel === k ? ' sel' : ''}`}
          title={k ? '누르면 매수 / 매도 버튼이 나옵니다 (주문은 주문 창에서 확인)' : undefined}
          onClick={k ? () => setSel((v) => (v === k ? null : k)) : undefined}
        >
          {fmtInt(p)}
          {d !== undefined && <small> {d > 0 ? '+' : ''}{d.toFixed(2)}%</small>}
          {onTrade && k && sel === k && (
            <span className="ob-pop" onClick={(e) => e.stopPropagation()}>
              <button type="button" className="buy" title={`${fmtInt(p)}원에 매수 주문창 열기`} onClick={() => (setSel(null), onTrade('buy', p))}>
                매수
              </button>
              <button type="button" className="sell" title={`${fmtInt(p)}원에 매도 주문창 열기`} onClick={() => (setSel(null), onTrade('sell', p))}>
                매도
              </button>
            </span>
          )}
        </td>
        <td className="ob-qty ob-bid">{side === 'bid' ? <><i style={{ width: `${(qty / max) * 100}%` }} /><span>{fmtInt(qty)}</span></> : null}</td>
      </tr>
    );
  };
  return (
    <table className="ob" ref={ref}>
      <tbody>
        {asks.map(([p, qty], i) => row(p, qty, 'ask', `a${i}`))}
        {bids.map(([p, qty], i) => row(p, qty, 'bid', `b${i}`))}
        {(ob.total_ask !== undefined || ob.total_bid !== undefined) && (
          <tr className="nohover ob-total">
            <td className="num loss">{fmtInt(ob.total_ask)}</td>
            <td className="center muted">총잔량</td>
            <td className="gain">{fmtInt(ob.total_bid)}</td>
          </tr>
        )}
      </tbody>
    </table>
  );
}
