// Update log
// - [2026-12-29] type=feat owner=claude (user: 종목별 빈 틱 채우기 표시) a badge says what the fill of this symbol's holes is doing
// - [2026-12-29] type=feat owner=claude (user: 차트 창 틱봉도 15:30 이후까지) the file bars go on with the NXT pre / after market (main windowTickBars)
// - [2026-12-24] type=perf owner=claude (REST tick back-fill: 20 calls per request (was 10) - main pages them in parallel ranges)
// - [2026-12-22] type=feat (user 2026-12-22: tick mode from the bot's tick file) a symbol with a g011 tick file today (the collector's
//   40) draws the whole day at once from the bot's N-tick bars (window.api.getTickBars -> r016 `bars --kind tick`: r009 bars, the same
//   boundaries the bot judges on, invalid bars grey) and refreshes them from its last bar every 5 s (60 s outside 09:00 - 15:40 / while
//   minimised) - no KIS call for it: the REST back-fill, the 3 s REST catch-up and '이전 틱' run only for symbols without a file (as
//   before; a code the host has no file for is asked again after 5 minutes). Realtime / REST trades do not roll into file bars (NXT
//   symbols' KIS trades count KRX + NXT volume, the file KRX only)
// - [2026-12-21] type=feat (user "반등감시 창 차트를 일반 차트 창과 동일하게") `embed`: the chart window drawn inside another window
//   (the rebound window's history) - its settings / symbol are kept by the host (embed.setOpts / setCode, not the store's window),
//   extra bells (the picked alert, embed.alerts), the bar to show (focusT) and the trading days a minute chart loads at least (minDays)
// - [2026-12-15] type=fix ((Codex 76) a refresh answered from the cache after a failed KIS call (ChartRes.cached) keeps the shown
//   data and its fetch time - the realtime trades rolled in since then stay - and shows the note)
// - [2026-12-02] type=feat (user 2026-12-02: RSI / ADX / VWAP on by default - default 이동평균 / 볼린저 / VWAP / RSI / MACD / ADX; a window
//   saved before gets RSI / ADX / VWAP once (opts.indV 2), later choices are kept; 기본값으로 button in the 지표 menu)
// - [2026-11-30] type=refactor (ParamsDialog moved to components/ParamsDialog.tsx - the index window uses it too)
// - [2026-11-24] type=feat (Chart option 선 이름 (opts.tags, default on) -> PriceChart lineLabels: name tags on the price-pane lines)
// - [2026-11-09] type=fix (Period settings: "RSI / ADX 계산" selects (MTS / Wilder); saved and typed parameters go through normalizeParams() -
//   periods are whole numbers (a typed 14.5 made RSI and its marks vanish), unknown values fall back to the defaults)
// - [2026-11-06] type=feat (Chart window: tick (realtime) / minute (1-60, 1-20 days) / day / week / month / year bars from KIS, candle /
//   line / OHLC style, overlays (MA 5/20/60/120, Bollinger, Ichimoku, VWAP) and panes (RSI, MACD, ADX, stochastic, Williams %R, MFI,
//   OBV) with editable periods, drawing tools (horizontal line, trend line, clear) kept per symbol, wheel zoom / drag pan, crosshair with
//   a data window, realtime trades rolled into the last bar, REST refresh every 15 s for minute charts. All choices are saved with the
//   window (layout))
// - [2026-11-06] type=feat (The data window moves to the right while the cursor is in the left half of the chart; buy / sell signal marks
//   on the indicator panes with an on / off check (saved); periods of the new indicators; ☆ button adds the symbol to watchlist groups.
//   The data window shows OHLCV + change only - indicator values are in the pane legends, a long list covered the lower panes)
// - [2026-11-06] type=fix (Tick charts stayed empty when the realtime connection was not on (the quote window showed "주기 조회"): the tick
//   chart now seeds its trades from the REST trade list (newest 30, KRX + NXT for NXT symbols) when it opens and keeps merging it every
//   3 s while realtime is down (every 10 s while it is on but this symbol had no realtime trade for 15 s); the toolbar note says which
//   source is used)
// - [2026-11-06] type=feat (Tick charts back-fill today's earlier trades like a broker HTS: on open they page backwards from now
//   (inquire_time_itemconclusion via 'ticks', 30 trades per call, 1,500 - 6,000 trades depending on the tick size) and draw as the pages
//   arrive; "◀ 이전 틱" loads more until the first trade of the day (cache cap 30,000). The REST catch-up uses the same API and fetches back to
//   the newest trade held, so trades are no longer lost when more than 30 arrive between polls)
// - [2026-11-06] type=fix (Catch-up keeps following `next` until the newest trade held when it started (it dropped the rest after one
//   call); the back-fill restarts on a new KST day)
// - [2026-11-06] type=feat (Toolbar warns when REST and realtime trades of the same shape carry different accumulated volumes (acmlMismatches))
// - [2026-11-12] type=feat (Earlier days on intraday charts: minute charts load 3 trading days by default (was today only); tick charts
//   show the previous trading day's 1-minute bars before today's tick bars - KIS serves individual trades of today only, so the earlier
//   day cannot be drawn as ticks (the toolbar says so). NXT mark next to the symbol search)
// - [2026-11-19] type=feat (The separate data window is gone: the hovered bar's date / OHLC / volume / change are the first line of the
//   chart's price legend (top left, like the AutoBotH chart))
// - [2026-11-19] type=perf (Charts are drawn from the cache at once (main process chartcache); an answer marked stale is refreshed right
//   away instead of after 15 - 60 s)
// - [2026-11-20] type=feat (Pane 투자자 누적 (user 2026-11-20): daily investor net buying ('investorDaily', about one year, cached in the
//   main process) summed over 1개월 / 3개월 / 6개월 / 1년 - buttons next to the indicator menu while the pane is on (saved); day / week /
//   month / year charts only)
// - [2026-11-20] type=feat (Pane heights by drag (user 2026-11-20): the price / volume split and the indicator pane height are saved with
//   the window (volR, oscH; a double click on the handle = automatic again). The 투자자 누적 pane says when it is loading or KIS refused)
// - [2026-11-20] type=fix (drop-downs inside the window (지표 / 기간 설정 / 관심종목 ☆) float over the app (FloatPop) and open toward the
//   side with room instead of being cut off at the window edge)
// - [2026-11-23] type=fix (user 2026-11-23: HTS functions do not follow the bot's operating hours - the chart draws every bar it gets; the 정규장만 filter below is removed)
// - [2026-11-20] type=feat (운용 시간 = 정규장만 (bot setting r001 ENABLE_NXT_SESSION off): tick / minute charts show 09:00 - 15:30 only)

// - [2026-11-20] type=fix (지표 menu / 기간 설정 close on a click outside them or Esc - before, only a click on the chart closed them)
// - [2026-11-20] type=fix (Switching 일 -> 분 (any bar kind / size / days / symbol) drew the old bars with the new settings until the new
//   data came: daily bars as minute bars got a dotted day line between every bar. The loaded data keeps the request it answers (key);
//   bars of another request are not drawn - "불러오는 중" instead)
// - [2026-11-30] type=feat (상한가 / 하한가 구간 표시 (user 2026-11-30): PriceChart priceLimits on - bands behind the bars that closed at
//   the daily limit, minute / tick / day charts)
// - [2026-11-30] type=perf (Chart drawing slowed down on busy stocks (user 2026-11-30): every realtime trade rebuilt the whole chart
//   (indicators, paths, name-tag placement). The bars now take the trades at most every 250 ms (useThrottled; a symbol change is
//   applied at once, so another symbol's trades never land on these bars))
// - [2026-11-30] type=fix (The index window's market panes (MARKET_PANES: 프로그램 / 등락 종목 / 상한·하한 / 신고·신저 / ADR) are not offered here)
import { kindLabel } from '../../../shared/rebound';
import type { Quote } from '../../../shared/kis';
import type { Balance, Fill } from '../../../shared/order';
import { useEffect, useMemo, useRef, useState } from 'react';
import { kstDay, useStore, type Win } from '../store';
import { useAccountEpoch } from '../liveBalance';
import { useStore as useBotStore } from '../../../bot/renderer/src/store';
import { kstToEpoch } from '../../../bot/shared/time';
import type { Trade } from '../../../bot/shared/types';
import { PriceChart } from '../components/PriceChart';
import { IndicatorToggles } from '../components/IndicatorToggles';
import { useTodayAlerts } from '../components/AlarmMark';
import { SymbolSearch } from '../components/SymbolSearch';
import { NxtTag } from '../components/NxtTag';
import { PriceAlertBell } from '../components/PriceAlertBell';
import { useCall, useOutsideClose, useRealtime, useSymbol } from '../hooks';
import { MIN_SIZES, TICK_SIZES, type Bar, type ChartKind } from '../../../shared/price';
import { INDEX_ONLY_PANES, INV_MONTHS, INV_MONTHS_LABEL, normalizeParams, OSCILLATORS, OVERLAYS, type IndicatorKey, type IndicatorParams, type InvMonths } from '../../../shared/indicators';

/** [2026-11-30] the chart window's indicator choice: all but the index window's 프로그램 (a market's data) */
const CHART_IND_KEYS: IndicatorKey[] = [...OVERLAYS, ...OSCILLATORS].filter((k) => !INDEX_ONLY_PANES.includes(k));
/** [2026-12-02] (user 2026-12-02) RSI / ADX / VWAP are on by default (with 이동평균 / 볼린저 / MACD as before) */
const CHART_IND_ADDED: IndicatorKey[] = ['vwap', 'rsi', 'adx'];
export const CHART_IND_DEFAULT: IndicatorKey[] = CHART_IND_KEYS.filter((k) => ['ma', 'bb', 'macd', ...CHART_IND_ADDED].includes(k));
/** a saved choice from before 2026-12-02 (indV < 2) gets RSI / ADX / VWAP once; later changes are kept as they are */
export function chartIndOf(ind: IndicatorKey[] | undefined, indV: unknown): IndicatorKey[] {
  if (!ind) return CHART_IND_DEFAULT;
  if (indV === 2) return ind;
  return CHART_IND_KEYS.filter((k) => ind.includes(k) || CHART_IND_ADDED.includes(k));
}
import { WatchStar } from './ListWindows';
import { ParamsDialog } from '../components/ParamsDialog';
import { FloatPop } from '../components/FloatPop';
import { acmlMismatches, applyTrades, tickBarsFromTrades, TRADE_CAP } from '../../../shared/live';
import { fillPollMs, fillText, fillTitle, type FillInfo } from '../../../bot/shared/tickFill';
import { botTickPollMs, botTickRowsToBars, botTickSince, kstIsoToEpoch, spliceBotTicks } from '../../../shared/botTicks';
import type { ChartRes, InvestorDay, TicksCursor, TicksRes } from '../../../shared/market';
import type { TradeTick } from '../../../shared/kis';

const KINDS: [ChartKind, string][] = [
  ['tick', '틱'],
  ['min', '분'],
  ['day', '일'],
  ['week', '주'],
  ['month', '월'],
  ['year', '년'],
];
const DAYS = [1, 2, 3, 5, 10, 20];
/** minute charts: trading days loaded when the window has no saved choice (today + the two days before) */
const DEFAULT_DAYS = 3;

// [2026-12-12] #5 shared 60s single-flight cache for account balance + today's fills overlay across open ChartWindow instances
// [2026-12-30] (user: 보유 평단 was missing after a buy / stayed after a sale) 15 s (was 60), and a balance that could be read decides
// alone: a symbol it does not hold shows no average from the bot's log
const OVERLAY_TTL_MS = 15_000;
/** a balance not renewed for this long says nothing any more */
const OVERLAY_BAL_MAX_MS = 120_000;
const chartOverlayCache: {
  key: string;
  at: number;
  balAt: number;
  bal: Balance | null;
  fills: Fill[] | null;
  inflight: Promise<void> | null;
} = { key: '', at: 0, balAt: 0, bal: null, fills: null, inflight: null };

async function loadChartOverlay(key: string): Promise<{ bal: Balance | null; fills: Fill[] | null }> {
  if (chartOverlayCache.key !== key) {
    chartOverlayCache.key = key;
    chartOverlayCache.at = 0;
    chartOverlayCache.bal = null;
    chartOverlayCache.fills = null;
    chartOverlayCache.inflight = null;
  }
  if (Date.now() - chartOverlayCache.at < OVERLAY_TTL_MS && (chartOverlayCache.bal || chartOverlayCache.fills)) {
    return { bal: chartOverlayCache.bal, fills: chartOverlayCache.fills };
  }
  if (!chartOverlayCache.inflight) {
    chartOverlayCache.inflight = Promise.all([
      window.hts.orderBalance().catch(() => ({ ok: false as const, error: '' })),
      window.hts.orderFills().catch(() => ({ ok: false as const, error: '' })),
    ])
      .then(([b, f]) => {
        if (chartOverlayCache.key !== key) return;
        if (b.ok) {
          chartOverlayCache.bal = b.data;
          chartOverlayCache.balAt = Date.now();
        } else if (Date.now() - chartOverlayCache.balAt > OVERLAY_BAL_MAX_MS) chartOverlayCache.bal = null;
        if (f.ok) chartOverlayCache.fills = f.data;
        chartOverlayCache.at = Date.now();
      })
      .finally(() => {
        chartOverlayCache.inflight = null;
      });
  }
  await chartOverlayCache.inflight;
  return { bal: chartOverlayCache.bal, fills: chartOverlayCache.fills };
}
/** [2026-11-29] minute charts: the most trading days the server gives, and how many are added when the chart is moved to its oldest bar */
const MAX_DAYS = 20;
const MORE_DAYS = 3;
const NO_BARS: Bar[] = [];
const NO_TRADES: TradeTick[] = [];
/** [2026-12-22] codes the bot's host has no tick file for today (or could not answer): `${code}|${ymd}` -> when to ask again.
 *  Shared by the windows, so switching symbols back and forth does not start a Python run each time */
const fileOff = new Map<string, number>();
const FILE_RETRY_NOFILE_MS = 5 * 60000;
const FILE_RETRY_ERR_MS = 60000;
const fileOffNow = (k: string) => (fileOff.get(k) ?? 0) > Date.now();
type FileTicks = { key: string; mode: 'probe' | 'on' | 'off'; bars: Bar[]; err: string; at: number; fill?: FillInfo };
type Draw = { h: number[]; t: { t1: number; p1: number; t2: number; p2: number }[] };

/** [2026-11-30] `v`, passed on at most every `ms` (the newest value after the wait); a new `key` passes at once */
function useThrottled<T>(v: T, ms: number, key: string): T {
  const [st, setSt] = useState({ v, key });
  const last = useRef(0);
  const latest = useRef(v);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  latest.current = v;
  useEffect(() => {
    if (st.key !== key) {
      if (timer.current) (clearTimeout(timer.current), (timer.current = null));
      last.current = Date.now();
      setSt({ v, key });
      return;
    }
    if (st.v === v) return;
    const wait = last.current + ms - Date.now();
    if (wait <= 0) {
      last.current = Date.now();
      setSt({ v, key });
    } else if (!timer.current) {
      timer.current = setTimeout(() => {
        timer.current = null;
        last.current = Date.now();
        setSt({ v: latest.current, key });
      }, wait);
    }
  }, [v, key]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => () => void (timer.current && clearTimeout(timer.current)), []);
  return st.key === key ? st.v : v;
}

/** [2026-12-21] a chart window drawn inside another window: the host keeps its settings and symbol */
export interface ChartEmbed {
  setOpts: (patch: Record<string, unknown>) => void;
  setCode: (code: string) => void;
  /** bells besides today's rebound alerts (deduplicated by id) */
  alerts?: { t: number; id: string; title: string; note?: string[] }[];
  /** the bar placed in view until the user zooms / pans */
  focusT?: number;
  /** minute charts load at least this many trading days (an alert of an earlier day) */
  minDays?: number;
  /** a new value draws the chart afresh (zoom / pan reset, focusT placed again) - the picked alert */
  viewKey?: string;
}

export function ChartWindow({ win, embed }: { win: Win; embed?: ChartEmbed }) {
  const setOptsWin = useStore((s) => s.setOpts);
  const setCodeWin = useStore((s) => s.setCode);
  const put = (patch: Record<string, unknown>) => (embed ? embed.setOpts(patch) : setOptsWin(win.id, patch));
  const pick = (c: string) => (embed ? embed.setCode(c) : setCodeWin(win.id, c));
  const auth = useStore((s) => s.auth);
  const sym = useSymbol(win.code);
  const rtOn = auth?.rt.status === 'on';
  const rtMsg = auth?.rt.msg;
  const botSnap = useBotStore((s) => s.snapshot);
  const mergeTrades = useStore((s) => s.mergeTrades);
  const tradesLive = useStore((s) => s.rt.trades[win.code]) || NO_TRADES;
  // [2026-11-30] the chart takes the realtime trades at most 4 times a second (a busy stock sends tens a second)
  const trades = useThrottled(tradesLive, 250, win.code);
  const o = win.opts as {
    kind?: ChartKind;
    tickN?: number;
    minN?: number;
    days?: number;
    ind?: IndicatorKey[];
    /** [2026-12-02] 2 = the saved `ind` already had the RSI / ADX / VWAP default added */
    indV?: number;
    stackChosen?: boolean;
    style?: 'candle' | 'line' | 'ohlc';
    params?: IndicatorParams;
    draw?: Record<string, Draw>;
    sig?: boolean;
    /** [2026-11-24] name tags on the price-pane lines (default on) */
    tags?: boolean;
    /** [2026-12-12] #5 show holding avg price line & today's fills on intraday charts (default on) */
    posOverlay?: boolean;
    invM?: InvMonths;
    volR?: number;
    oscH?: number;
    /** [2026-11-21] volume pane on / off (default on) */
    vol?: boolean;
    /** [2026-11-21] pane heights set by dragging, by key ('volume' or an indicator key) */
    paneH?: Record<string, number>;
  };
  const kind = o.kind || (win.type === 'chartIndex' ? 'min' : 'day');
  const n = kind === 'tick' ? o.tickN || 30 : o.minN || 1;
  const days = o.days || DEFAULT_DAYS;
  const stacked = win.type === 'chartIndex';
  const defaults = stacked ? CHART_IND_DEFAULT.filter(k => !['rsi','macd','adx'].includes(k)) : CHART_IND_DEFAULT;
  const oldDefault = !o.stackChosen && o.ind?.length === CHART_IND_DEFAULT.length && CHART_IND_DEFAULT.every(k => o.ind?.includes(k));
  const ind = (stacked && (!o.ind || oldDefault) ? defaults : chartIndOf(o.ind, o.indV)).filter((k) => !INDEX_ONLY_PANES.includes(k));
  // [2026-12-02] the one-time RSI / ADX / VWAP addition is saved with the window (a box unchecked afterwards stays off)
  useEffect(() => {
    if (o.ind && (o.indV !== 2 || (stacked && oldDefault))) put({ ind, indV: 2, stackChosen: stacked });
  }, [o.ind, o.indV]); // eslint-disable-line react-hooks/exhaustive-deps
  const params = useMemo(() => normalizeParams(o.params), [o.params]);
  const draw = o.draw?.[win.code] || { h: [], t: [] };
  const intraday = kind === 'tick' || kind === 'min';
  // [2026-11-23] previous close for the reference line when the chart holds today's bars only
  const refQuote = useCall<Quote>('quote', [win.code], 60000, intraday);
  // [2026-11-23] today's rebound alerts of this symbol as bells on tick / minute charts
  const todayAlerts = useTodayAlerts().get(win.code);
  const extraBells = embed?.alerts;
  const bells = useMemo(() => {
    const today: { t: number; id: string; title: string; note?: string[] }[] =
      intraday && todayAlerts
        ? todayAlerts.map((a) => {
            const hm = (t: number) => new Date(t + 9 * 3600000).toISOString().slice(11, 16);
            return { t: a.res.snap.t, id: a.id, title: `${kindLabel(a.res)} 알림 · ${hm(a.at)} 감지 (봉 ${hm(a.res.snap.t)})${a.res.setup ? '' : ` · 가점 ${a.res.score}점`} · 누르면 내역 표시` };
          })
        : [];
    // [2026-12-21] the host's bells (the picked alert) on tick / minute charts; one bell per alert
    const extra = intraday ? extraBells || [] : [];
    const all = [...extra, ...today.filter((b) => !extra.some((x) => x.id === b.id))];
    return all.length ? all : undefined;
  }, [intraday, todayAlerts, extraBells]);
  const shown = useMemo(() => ind.filter((k) => (k !== 'vwap' || intraday) && (k !== 'investor' || !intraday)), [ind.join(), intraday]); // eslint-disable-line react-hooks/exhaustive-deps
  const invOn = shown.includes('investor');
  const invM: InvMonths = INV_MONTHS.includes(o.invM as InvMonths) ? (o.invM as InvMonths) : 3;
  useRealtime(win.code, { trades: true });

  const [res, setRes] = useState<ChartRes & { at: number; key?: string }>({ bars: [], at: 0 });
  const reqKey = `${win.code}|${kind}|${n}|${days}`;
  // [2026-11-29] earlier days loaded because the user moved the minute chart to its oldest bar (user 2026-11-29: zooming out showed at
  // most the chosen days). Not stored: a new symbol / bar size / day choice starts from the chosen days again
  const [more, setMore] = useState<{ key: string; days: number }>({ key: '', days: 0 });
  const moreDays = more.key === reqKey ? more.days : 0;
  const loadDays = kind === 'min' ? Math.min(MAX_DAYS, Math.max(days, embed?.minDays || 0) + moreDays) : days;
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState('');
  const [chartKey, setChartKey] = useState(0);
  // [2026-11-28] the wheel zoom stays when the symbol changes (user): bar count per bar kind / size, for this window while it is open
  const [zoom, setZoom] = useState<Record<string, number>>({});
  const [panel, setPanel] = useState<'' | 'ind' | 'params'>('');
  const [tool, setTool] = useState<'none' | 'hline' | 'tline'>('none');
  const panelRef = useOutsideClose<HTMLSpanElement>(panel !== '', () => setPanel(''));
  const sig = o.sig ?? true;
  const tags = o.tags ?? true;
  const posOverlay = o.posOverlay !== false;
  const acctEpoch = useAccountEpoch();
  const overlayKey = auth?.status === 'in' && auth.mode !== 'guest' ? `${auth.mode}|${auth.env}|${acctEpoch}` : '';
  const [acctOverlay, setAcctOverlay] = useState<{ bal: Balance | null; fills: Fill[] | null }>(() => ({
    bal: chartOverlayCache.key === overlayKey ? chartOverlayCache.bal : null,
    fills: chartOverlayCache.key === overlayKey ? chartOverlayCache.fills : null,
  }));
  useEffect(() => {
    if (!posOverlay || !overlayKey || win.min) return;
    let alive = true;
    const poll = () =>
      void loadChartOverlay(overlayKey).then((d) => {
        if (alive) setAcctOverlay(d);
      });
    poll();
    const id = window.setInterval(poll, OVERLAY_TTL_MS);
    return () => {
      alive = false;
      window.clearInterval(id);
    };
  }, [posOverlay, overlayKey, win.min]);

  const overlayBuyPrice = useMemo(() => {
    if (!posOverlay) return undefined;
    const h = acctOverlay.bal?.holdings.find((x) => x.code === win.code);
    if (h && h.qty > 0 && h.avgPrice > 0) return h.avgPrice;
    if (acctOverlay.bal) return undefined; // the account was read and does not hold it
    const bp = botSnap?.symbols.find((s) => s.code === win.code)?.position?.buyPrice;
    return bp && bp > 0 ? bp : undefined;
  }, [posOverlay, acctOverlay.bal, botSnap, win.code]);

  const overlayTrades = useMemo<Trade[]>(() => {
    if (!posOverlay || !intraday) return [];
    const todayYmd = new Date(Date.now() + 9 * 3600000).toISOString().slice(0, 10);
    const out: Trade[] = [];
    for (const f of acctOverlay.fills || []) {
      if (f.code !== win.code || !(f.qty > 0) || !(f.price > 0) || f.time.length < 6) continue;
      const hhmmss = `${f.time.slice(0, 2)}:${f.time.slice(2, 4)}:${f.time.slice(4, 6)}`;
      const ts = kstToEpoch(todayYmd, hhmmss);
      if (!Number.isFinite(ts)) continue;
      out.push({
        code: f.code,
        name: f.name,
        side: f.side === 'buy' ? 'BUY' : 'SELL',
        ts,
        price: f.price,
        qty: f.qty,
        reason: '계좌 체결',
        raw: '',
      });
    }
    if (out.length) return out;
    const todayCompact = todayYmd.replace(/-/g, '');
    if (botSnap?.date !== todayCompact) return [];
    return (botSnap.trades || []).filter((t) => !t.paper && t.code === win.code);
  }, [posOverlay, intraday, acctOverlay.fills, botSnap, win.code]);
  const bodyRef = useRef<HTMLDivElement>(null);
  const [h, setH] = useState(300);

  useEffect(() => {
    const el = bodyRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setH(el.clientHeight));
    ro.observe(el);
    setH(el.clientHeight);
    return () => ro.disconnect();
  }, []);

  // load (and refresh minute charts every 15 s; day+ charts every 60 s)
  useEffect(() => {
    let alive = true;
    let timer: ReturnType<typeof setTimeout> | null = null;
    const load = async (refresh: boolean) => {
      if (!refresh) (setLoading(true), setErr(''));
      const r = await window.hts.call<ChartRes>('chart', { code: win.code, kind, n, days: loadDays, refresh });
      if (!alive) return;
      setLoading(false);
      const rk = `${win.code}|${kind}|${n}|${days}`;
      // [2026-12-15] (Codex 76) a failed refresh answered from the cache: keep the shown data and its fetch time (the realtime trades
      // rolled in since then would be dropped), show the note
      if (r.ok && refresh && r.data.cached) setRes((p) => (p.key === rk ? { ...p, note: r.data.note } : p));
      else if (r.ok) setRes({ ...r.data, at: Date.now(), key: rk });
      else if (!refresh) (setErr(r.error), setRes({ bars: [], at: 0 }));
      // [2026-11-19] a cached chart is drawn at once; when it is old the missing part is fetched right away
      const soon = r.ok && r.data.stale;
      if (kind !== 'tick') timer = setTimeout(() => void load(true), soon ? 0 : kind === 'min' ? (rtOn ? 30000 : 15000) : 60000);
    };
    void load(false);
    return () => {
      alive = false;
      if (timer) clearTimeout(timer);
    };
  }, [win.code, kind, n, days, loadDays, rtOn]);

  // [2026-11-20] investor net buying for the 투자자 누적 pane (main process caches it; asked again every 5 minutes)
  const [inv, setInv] = useState<{ code: string; rows: InvestorDay[]; err: string }>({ code: '', rows: [], err: '' });
  useEffect(() => {
    if (!invOn) return;
    let alive = true;
    let timer: ReturnType<typeof setTimeout> | null = null;
    const load = async () => {
      const r = await window.hts.call<InvestorDay[]>('investorDaily', win.code);
      if (!alive) return;
      if (r.ok) setInv({ code: win.code, rows: r.data, err: '' });
      else setInv((v) => (v.code === win.code ? { ...v, err: r.error } : { code: win.code, rows: [], err: r.error }));
      timer = setTimeout(() => void load(), 300000);
    };
    void load();
    return () => {
      alive = false;
      if (timer) clearTimeout(timer);
    };
  }, [win.code, invOn]);
  const invRows = inv.code === win.code ? inv.rows : undefined;

  // tick chart back-fill: today's earlier trades paged backwards (30 per call) from now; "이전 틱" loads more
  const [fill, setFill] = useState<{ busy: boolean; loaded: number; done: boolean; skipped: number }>({ busy: false, loaded: 0, done: false, skipped: 0 });
  const cursor = useRef<TicksCursor | null>(null);
  const fillGen = useRef(0);
  const loadOlder = async (target: number, gen: number) => {
    setFill((f) => ({ ...f, busy: true }));
    let got = 0;
    while (got < target && fillGen.current === gen) {
      const r = await window.hts.call<TicksRes>('ticks', { code: win.code, cursor: cursor.current || undefined, pages: 20 });
      if (fillGen.current !== gen) return;
      if (!r.ok) {
        setFill((f) => ({ ...f, busy: false }));
        return;
      }
      mergeTrades(win.code, r.data.trades);
      got += r.data.trades.length;
      cursor.current = r.data.next;
      const done = !r.data.next || (useStore.getState().rt.trades[win.code]?.length || 0) >= TRADE_CAP;
      setFill((f) => ({ busy: !done && got < target, loaded: f.loaded + r.data.trades.length, done, skipped: f.skipped + r.data.skipped }));
      if (done) return;
    }
  };
  const fillTarget = Math.max(1500, Math.min(6000, n * 100));
  // a new KST day restarts the back-fill (the trade cache is dropped by the store; the old cursor / done state belong to yesterday)
  const [day, setDay] = useState(kstDay);
  useEffect(() => {
    if (kind !== 'tick') return;
    const t = setInterval(() => setDay(kstDay()), 60000);
    return () => clearInterval(t);
  }, [kind]);

  // [2026-12-22] the bot's tick file: the whole day's N-tick bars at once, then a refresh from the last bar (r016 `bars --kind tick`)
  const ymd = day.replace(/-/g, '');
  const ftKey = `${win.code}|${n}|${ymd}`;
  const offKey = `${win.code}|${ymd}`;
  const [ft, setFt] = useState<FileTicks>({ key: '', mode: 'off', bars: NO_BARS, err: '', at: 0 });
  const minimised = !!win.min;
  const minRef = useRef(minimised);
  minRef.current = minimised;
  useEffect(() => {
    if (kind !== 'tick') return;
    const getTickBars = window.api?.getTickBars;
    const offState = (err: string): FileTicks => ({ key: ftKey, mode: 'off', bars: NO_BARS, err, at: Date.now() });
    if (!getTickBars) {
      setFt(offState(''));
      return;
    }
    let alive = true;
    let timer: ReturnType<typeof setTimeout> | null = null;
    let held: Bar[] = NO_BARS;
    let heldGen = '';
    let fillMs: number | null = null; // the holes of today are being filled: ask again sooner than once a minute after the close
    const later = (ms: number) => (timer = setTimeout(() => void step(), ms));
    const step = async (): Promise<void> => {
      const since = held.length ? botTickSince(held) : undefined;
      let r: Awaited<ReturnType<typeof getTickBars>>;
      try {
        r = await getTickBars({ code: win.code, date: ymd, ticks: n, since });
      } catch (e) {
        r = { ok: false, error: (e as Error)?.message || String(e) }; // (Codex 1 P2) a rejected call takes the failure path (retried)
      }
      if (!alive) return;
      if (r.ok && r.data) {
        const fresh = botTickRowsToBars(r.data.columns, r.data.bars);
        // (Codex 1 P1) a refresh starts with the bar it was asked from, from the same host connection - else the source changed
        // (another host, the file rewritten): the whole day again instead of mixing two sources
        if (since && (r.gen !== heldGen || !fresh.length || fresh[0].t !== kstIsoToEpoch(since))) {
          held = NO_BARS;
          heldGen = '';
          return step();
        }
        if (!held.length && !fresh.length) {
          // a file without a regular-session bar yet (before 09:00): the KIS trades meanwhile, the file again in a minute
          fileOff.set(offKey, Date.now() + FILE_RETRY_ERR_MS);
          setFt(offState(''));
          return void later(FILE_RETRY_ERR_MS);
        }
        const next = since ? spliceBotTicks(held, fresh, kstIsoToEpoch(since)) : fresh;
        const changed = next !== held;
        held = next;
        heldGen = r.gen || '';
        fileOff.delete(offKey);
        setFt((f) => (!changed && f.key === ftKey && f.mode === 'on' && !f.err && JSON.stringify(f.fill) === JSON.stringify(r.fill) ? f : { key: ftKey, mode: 'on', bars: held, err: '', at: Date.now(), fill: r.fill }));
        fillMs = fillPollMs(r.fill);
      } else if (held.length) {
        setFt((f) => (f.key === ftKey ? { ...f, err: r.error || '갱신 실패' } : f)); // keep the bars, ask again
      } else {
        const wait = r.noFile ? FILE_RETRY_NOFILE_MS : FILE_RETRY_ERR_MS;
        fileOff.set(offKey, Date.now() + wait);
        setFt(offState(r.noFile || r.offline ? '' : r.error || ''));
        return void later(wait);
      }
      const ms = botTickPollMs(Date.now(), minRef.current);
      later(fillMs !== null && !minRef.current ? Math.min(ms, fillMs) : ms);
    };
    const until = fileOff.get(offKey) ?? 0;
    if (until > Date.now()) {
      setFt(offState(''));
      later(until - Date.now());
    } else {
      setFt({ key: ftKey, mode: 'probe', bars: NO_BARS, err: '', at: 0 });
      void step();
    }
    return () => {
      alive = false;
      if (timer) clearTimeout(timer);
    };
  }, [kind, ftKey]); // eslint-disable-line react-hooks/exhaustive-deps
  const fileOn = kind === 'tick' && ft.key === ftKey && ft.mode === 'on';
  // the KIS trade path (back-fill, catch-up, 이전 틱): only for a symbol without a file. Before this window's first answer the shared
  // 'no file' note decides, so a new tick size of a REST symbol does not restart its back-fill
  const restMode = kind === 'tick' && (ft.key === ftKey ? ft.mode === 'off' : fileOffNow(offKey));

  useEffect(() => {
    if (!restMode) return;
    const gen = ++fillGen.current;
    cursor.current = null;
    setFill({ busy: true, loaded: 0, done: false, skipped: 0 });
    void loadOlder(fillTarget, gen);
    return () => void fillGen.current++;
  }, [restMode, win.code, day]); // eslint-disable-line react-hooks/exhaustive-deps

  // catch up with REST while realtime is not delivering (every 3 s while it is down; every 10 s while it is on but this symbol had no
  // realtime trade for 15 s - a refused subscription), from now back to the newest trade already held
  useEffect(() => {
    if (!restMode) return;
    let alive = true;
    let timer: ReturnType<typeof setTimeout> | null = null;
    /** an unfinished catch-up (gap longer than one poll's calls): the next poll continues it before looking at new trades */
    let pending: { cursor: TicksCursor; until: number } | null = null;
    const poll = async () => {
      const st = useStore.getState().rt;
      const rtAt = st.quotes[win.code]?.at || 0;
      if (!rtOn || Date.now() - rtAt > 15000) {
        // fetch from now back to the newest trade held when this catch-up started (fixed), following `next` past one call's pages
        const until = pending?.until ?? (st.trades[win.code] || []).reduce((m, t) => Math.max(m, t.acml || 0), 0);
        let cur: TicksCursor | undefined = pending?.cursor;
        pending = null;
        for (let i = 0; i < 6; i++) {
          const r = await window.hts.call<TicksRes>('ticks', { code: win.code, cursor: cur, pages: until ? 10 : 1, until: until || undefined });
          if (!alive) return;
          if (!r.ok) {
            // keep the unfinished range for the next poll (only when something was already fetched past `until`)
            if (cur && until) pending = { cursor: cur, until };
            break;
          }
          mergeTrades(win.code, r.data.trades);
          const reached = !until || r.data.trades.some((t) => (t.acml || 0) <= until);
          if (reached || !r.data.next) break;
          cur = r.data.next;
          if (i === 5) pending = { cursor: cur, until };
        }
      }
      timer = setTimeout(() => void poll(), rtOn ? 10000 : 3000);
    };
    timer = setTimeout(() => void poll(), rtOn ? 10000 : 3000);
    return () => {
      alive = false;
      if (timer) clearTimeout(timer);
    };
  }, [restMode, win.code, rtOn, mergeTrades]);

  // tick chart: the previous trading day's 1-minute bars in front of today's tick bars (KIS has no trade list of earlier days)
  const [prevMin, setPrevMin] = useState<{ key: string; bars: Bar[] }>({ key: '', bars: NO_BARS });
  const prevKey = `${win.code}|${day}`;
  useEffect(() => {
    if (kind !== 'tick') return;
    let alive = true;
    void window.hts.call<ChartRes>('chart', { code: win.code, kind: 'min', n: 1, days: 2 }).then((r) => {
      if (!alive || !r.ok) return;
      // KST midnight of today: only bars of earlier days are kept
      const day0 = Math.floor((Date.now() + 9 * 3600000) / 86400000) * 86400000 - 9 * 3600000;
      setPrevMin({ key: prevKey, bars: r.data.bars.filter((b) => b.t < day0) });
    });
    return () => {
      alive = false;
    };
  }, [kind, prevKey]); // eslint-disable-line react-hooks/exhaustive-deps
  const prevBars = kind === 'tick' && prevMin.key === prevKey ? prevMin.bars : NO_BARS;

  const allBars: Bar[] = useMemo(() => {
    if (kind === 'tick') {
      // [2026-12-22] the file's bars as they are (no trades rolled in); nothing while the file is still being asked for
      if (!fileOn && !restMode) return NO_BARS;
      const tb = fileOn ? ft.bars : tickBarsFromTrades(trades, n);
      return prevBars.length ? [...prevBars, ...tb] : tb; // (Codex 1 P2) the previous day also while today has no bar yet
    }
    // [2026-11-20] only the data of the current request (another kind's bars must not be drawn with these settings)
    if (res.key !== reqKey) return NO_BARS;
    // trades after the REST fetch time roll into the bars (REST data is newest up to about its fetch time)
    return applyTrades(res.bars, trades, kind, n, res.at - 1000);
  }, [res, trades, kind, n, prevBars, reqKey, fileOn, restMode, ft.bars]);
  const bars = allBars;   // [2026-11-23] every bar - the bot's operating hours do not limit the HTS chart

  // REST and realtime trades must share one accumulated-volume basis, or the same trade is counted twice - shown when it happens
  const mismatch = useMemo(() => (restMode ? acmlMismatches(trades) : 0), [restMode, trades]);
  const badBars = useMemo(() => (fileOn ? ft.bars.reduce((k, b) => k + (b.bad ? 1 : 0), 0) : 0), [fileOn, ft.bars]);
  const lastFileT = fileOn && ft.bars.length ? ft.bars[ft.bars.length - 1].t2 ?? ft.bars[ft.bars.length - 1].t : 0;

  const saveDraw = (d: Draw) => put({ draw: { ...(o.draw || {}), [win.code]: d } });
  const chartH = Math.max(stacked ? 440 : 200, h);
  const nOsc = shown.filter((k) => OSCILLATORS.includes(k)).length + (o.vol === false ? 0 : 1);
  const autoOsc = Math.max(56, Math.min(100, Math.floor((chartH * 0.42) / Math.max(1, nOsc)) - 8));
  // a height set by dragging, kept inside what the window can show (price + volume keep at least 140 px)
  const oscH = stacked ? Math.min(autoOsc, Math.max(36,chartH*.09)) : autoOsc;
  const invNote = !invOn ? '' : inv.err && inv.code === win.code ? `조회 오류: ${inv.err}` : !invRows ? '불러오는 중…' : invRows.length ? '' : '투자자 데이터 없음';

  return (
    <div className="chart-win">
      <div className="win-tb">
        <SymbolSearch compact value={win.code} onPick={(c) => pick(c)} />
        <NxtTag code={win.code} />
        <WatchStar code={win.code} />
        <PriceAlertBell code={win.code} name={sym?.name || win.code} price={refQuote.data?.price || (bars.length ? bars[bars.length - 1].c : undefined)} />
        <span className="seg">
          {KINDS.map(([k, l]) => (
            <button key={k} className={kind === k ? 'on' : ''} onClick={() => put({ kind: k })}>
              {l}
            </button>
          ))}
        </span>
        {kind === 'tick' && (
          <select value={n} onChange={(e) => put({ tickN: Number(e.target.value) })}>
            {TICK_SIZES.map((v) => (
              <option key={v} value={v}>
                {v}틱
              </option>
            ))}
          </select>
        )}
        {kind === 'min' && (
          <>
            <select value={n} onChange={(e) => put({ minN: Number(e.target.value) })}>
              {MIN_SIZES.map((v) => (
                <option key={v} value={v}>
                  {v}분
                </option>
              ))}
            </select>
            <select value={days} onChange={(e) => put({ days: Number(e.target.value) })} title={`불러올 거래일 수 (지난 날짜 분봉은 실전 서버에서만). 차트를 가장 오래된 봉까지 옮기면 이전 날짜를 ${MORE_DAYS}일씩 더 불러옵니다 (최대 ${MAX_DAYS}일)`}>
              {DAYS.map((v) => (
                <option key={v} value={v}>
                  {v}일
                </option>
              ))}
            </select>
            {moreDays > 0 && (
              <span className="muted small" title={`차트를 왼쪽 끝까지 옮겨 이전 날짜를 더 불러왔습니다 (최대 ${MAX_DAYS}일). 종목 · 봉 · 일수를 바꾸면 다시 ${days}일부터입니다`}>
                {loading ? `이전 날짜 불러오는 중… (${loadDays}일)` : `${loadDays}일${loadDays >= MAX_DAYS ? ' (최대)' : ''}`}
              </span>
            )}
          </>
        )}
        <select value={o.style || 'candle'} onChange={(e) => put({ style: e.target.value })} title="차트 형태">
          <option value="candle">캔들</option>
          <option value="ohlc">OHLC 바</option>
          <option value="line">라인</option>
        </select>
        <span className="dropdown" ref={panelRef}>
          <button className={panel === 'ind' ? 'on' : ''} onClick={() => setPanel(panel === 'ind' ? '' : 'ind')}>
            지표 ({ind.length + (o.vol === false ? 0 : 1)}) ▾
          </button>
          {panel === 'ind' && (
            <FloatPop className="popover ind-pop" onMouseDown={(e) => e.stopPropagation()}>
              <IndicatorToggles value={ind} onChange={(v) => put({ ind: v, indV: 2, stackChosen: stacked })} kind={kind} keys={CHART_IND_KEYS} params={params} volume={o.vol !== false} onVolume={(on) => put({ vol: on })} />
              <span className="ind-pop-foot">
                <button className="mini" onClick={() => put({ ind: defaults, indV: 2, stackChosen: stacked, vol: true })} title={stacked ? "이동평균 · 볼린저 · VWAP + 거래량" : "이동평균 · 볼린저 · VWAP · RSI · MACD · ADX + 거래량"}>
                  기본값으로
                </button>
                <label className="check" title="보조지표 창에 매수(빨강 ▲) / 매도(파랑 ▼) 신호 표시">
                  <input type="checkbox" checked={sig} onChange={(e) => put({ sig: e.target.checked })} /> 매수/매도 신호
                </label>
                <label className="check" title="이동평균·VWAP 등 가격 차트의 선마다 이름을 빈 곳에 표시">
                  <input type="checkbox" checked={tags} onChange={(e) => put({ tags: e.target.checked })} /> 선 이름
                </label>
                <label className="check" title="현재 보유 종목의 평균단가 선과 오늘 체결 마커를 차트에 표시">
                  <input type="checkbox" checked={posOverlay} onChange={(e) => put({ posOverlay: e.target.checked })} /> 보유·체결
                </label>
                <button className="mini" onClick={() => setPanel('params')}>
                  기간 설정…
                </button>
              </span>
            </FloatPop>
          )}
          {panel === 'params' && <ParamsDialog value={params} onSave={(p) => put({ params: p })} onClose={() => setPanel('')} />}
        </span>
        {invOn && (
          <span className="seg" title={`투자자 누적 순매수 기간${inv.err && inv.code === win.code ? ` - 조회 오류: ${inv.err}` : ''}`}>
            {INV_MONTHS.map((m) => (
              <button key={m} className={invM === m ? 'on' : ''} onClick={() => put({ invM: m })}>
                {INV_MONTHS_LABEL[m]}
              </button>
            ))}
          </span>
        )}
        <span className="seg tools" title="그리기 도구 (가격 영역 클릭)">
          <button className={tool === 'none' ? 'on' : ''} onClick={() => setTool('none')}>
            ↖
          </button>
          <button className={tool === 'hline' ? 'on' : ''} onClick={() => setTool('hline')} title="수평선: 가격 영역을 클릭">
            ―
          </button>
          <button className={tool === 'tline' ? 'on' : ''} onClick={() => setTool('tline')} title="추세선: 두 점을 차례로 클릭">
            ╱
          </button>
          <button onClick={() => saveDraw({ h: [], t: [] })} title="이 종목의 그린 선 모두 지우기" disabled={!draw.h.length && !draw.t.length}>
            지우기
          </button>
        </span>
        {restMode && (
          <button className="mini" disabled={fill.busy || fill.done} onClick={() => void loadOlder(fillTarget, fillGen.current)} title={`오늘 이전 체결을 ${fillTarget.toLocaleString()}건 더 불러옵니다 (30건씩 조회)`}>
            ◀ 이전 틱
          </button>
        )}
        <button className="mini" onClick={() => (setChartKey((k) => k + 1), setZoom((z) => ({ ...z, [`${kind}/${n}`]: 0 })))} title="확대·이동 초기화 (차트 더블클릭)">
          ⟲
        </button>
        {fileOn && ft.fill && (
          <span className={`fill-badge ${ft.fill.state}`} title={fillTitle(ft.fill)}>
            {fillText(ft.fill)}
          </span>
        )}
        <span className="muted small">
          {loading ? '불러오는 중…' : err ? '' : `${bars.length.toLocaleString()}봉`}
          {fileOn
            ? ` · 봇 틱 파일 (봇 판정과 같은 틱 경계, 마지막 체결 ${new Date(lastFileT + 9 * 3600000).toISOString().slice(11, 19)})` +
              (badBars ? ` · 회색 ${badBars}봉 = 무효봉 (체결 누락 - 봇은 판정 안 함)` : '') +
              (prevBars.length ? ' · 이전 거래일은 1분봉' : '') +
              (ft.err ? ` · ⚠ 갱신 실패: ${ft.err}` : ` · ${minimised ? 60 : botTickPollMs(Date.now(), false) / 1000}초마다 갱신`)
            : kind === 'tick' && !restMode
            ? ' · 봇 틱 파일 확인 중…'
            : kind === 'tick'
            ? ` · ${fill.busy ? `이전 체결 불러오는 중… ${fill.loaded.toLocaleString()}건` : fill.done ? '오늘 첫 체결까지 불러옴' : `이전 체결 ${fill.loaded.toLocaleString()}건 불러옴`}` +
              (fill.skipped ? ` (초당 30건 넘는 ${fill.skipped}개 구간은 일부 누락)` : '') +
              (prevBars.length ? ' · 이전 거래일은 1분봉 (지난 날짜 틱은 KIS 미제공)' : '') +
              (mismatch >= 3 ? ` · ⚠ 실시간·조회 체결 대조 불일치 ${mismatch}건 (중복 가능)` : '') +
              (rtOn ? ' · 실시간' : ` · 실시간 미연결${rtMsg ? ` (${rtMsg})` : ''} - 3초마다 조회`) +
              (ft.key === ftKey && ft.err ? ` · 봇 틱 파일 조회 실패: ${ft.err}` : '')
            : res.note
              ? ` · ${res.note}`
              : ''}
        </span>
      </div>
      <div className="chart-body" style={stacked ? {overflowY:"auto"} : undefined} ref={bodyRef} onMouseDown={() => panel && setPanel('')}>
        {err && <div className="empty">{err}</div>}
        {!err && !loading && !bars.length && <div className="empty">{kind === 'tick' ? (restMode || fileOn ? '체결을 기다리는 중입니다 (거래가 있는 시간에만 쌓입니다).' : '봇 틱 파일을 불러오는 중입니다…') : '봉이 없습니다.'}</div>}
        {bars.length > 0 && (
          <PriceChart
            key={`${chartKey}/${win.code}/${kind}/${n}/${days}/${embed?.viewKey ?? ''}`}
            bars={bars}
            kind={kind}
            n={n}
            indicators={shown}
            investor={invRows}
            invMonths={invM}
            invNote={invNote}
            volume={o.vol !== false}
            paneHeights={o.paneH}
            onPaneHeights={(m) => put({ paneH: m })}
            viewCount={zoom[`${kind}/${n}`] || undefined}
            onViewCount={(c) => setZoom((z) => ({ ...z, [`${kind}/${n}`]: c }))}
            onReachStart={kind === 'min' && loadDays < MAX_DAYS ? () => setMore({ key: reqKey, days: Math.min(MAX_DAYS - days, moreDays + MORE_DAYS) }) : undefined}
            onRemovePane={(k) => (k === 'volume' ? put({ vol: false }) : put({ ind: ind.filter((x) => x !== k), indV: 2, stackChosen: stacked }))}
            trades={overlayTrades}
            buyPrice={overlayBuyPrice}
            refClose={refQuote.data?.prevClose}
            priceLimits
            alerts={bells}
            onAlertClick={(id) => void window.hts.reboundHistoryPopup(id)}
            focusT={embed?.focusT}
            date=""
            mode="index"
            axis="right"
            left={6}
            right={70}
            market={stacked ? {code:win.code,kind,n} : undefined}
            height={chartH}
            oscHeight={oscH}
            interactive
            tooltip={false}
            signals={sig}
            lineLabels={tags}
            params={params}
            style={o.style || 'candle'}
            tool={tool}
            hlines={draw.h}
            tlines={draw.t}
            onAddHline={(p) => saveDraw({ ...draw, h: [...draw.h, p] })}
            onAddTline={(l) => saveDraw({ ...draw, t: [...draw.t, l] })}
          />
        )}
      </div>
    </div>
  );
}
