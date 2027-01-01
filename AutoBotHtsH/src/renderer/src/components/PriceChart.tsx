import { ChartContext } from './ChartContext';
import type { MarketSelection } from '../../../shared/chartContext';
/*
// - [2026-11-23] type=feat (props.alerts: bells over the bars where a rebound alert was raised (user 2026-11-23) - drawn above the high
//   of the bar that holds the alert's bar time, tooltip with the alert, a click calls onAlertClick)
// - [2026-11-23] type=feat (Tick / minute charts draw the previous trading day's close as a dotted reference line with its
//    price (user 2026-11-23): the last bar of the day before among the bars, else the last warm-up bar, else props.refClose (the
//    quote's previous close). The price scale reaches it when it is within 15 % of the shown range)
// - [2026-11-30] type=fix (The newest day's reference close is the quote's previous close (KRX base price) when that day is today -
//   the last bar of the day before was the 20:00 NXT print for NXT symbols, so the last-price tag / legend / 전일 종가 line differed
//   from the quote and watch-list windows)
// - [2026-11-24] type=feat (Last-price tag on the right axis: price, then the change % on a second line (user 2026-11-24); colour by
//   the sign against the previous close - red up, blue down, black flat)
 * Update log
 * - [2026-12-22] type=feat - tick bars with bad (the bot's file, r009 invalid) are grey candles; the legend says 무효봉 (체결 누락)
 * - [2026-12-18] type=feat owner=copilot - (user 2026-12-18) the tag column right of the newest bar reads "25,090 MA5": values
 *   right-aligned on their last digit (the widest value sets the column), names after them; the 보유 평단 tag moves above or below
 *   that column when its height falls inside it, joined to its line by a leader, so the MA values stay in order
 * - [2026-12-05] type=fix - (user 2026-12-05) The top-left legend block gets a backdrop and the 전일 종가 label moves to the right end
 *   when it would fall into that block (the two overlapped); an alert note box wraps its lines to about 42 % of the pane width
 *   instead of one line as wide as the longest reason; the hovered bar's value box of the price pane sits next to that bar (above
 *   its high, else below its low) and every value box has a solid leader line to the point it describes
 * - [2026-12-12] type=feat - (user) MA lines = the periods computed (params.maPeriods, default 5/20/60/200, up to 300), each line
 *   as thick as params.maWidths (1..5 x the normal width, default 1 - replaces the fixed 3x MA200); colors --ma-5..6 for 200 / 300
 * - [2026-11-24] type=feat - line name tags also show the line's latest visible value (e.g. "MA5 70,450")
 * - [2026-12-14] type=feat - (user 2026-12-14) the name tags stand in one column in the empty strip right of the newest bar (value
 *   order, highest on top, no overlap) when it is wide enough (lineLabels.stackLabelsRight), else on the lines as before
 * - [2026-11-24] type=feat - props.lineLabels: name tags (MA5 / VWAP / 볼린저 중 / 엔벨 / 채널 / 전환 / 기준) on the price-pane lines,
 *   placed by lineLabels.ts where they cover no candle, other line, legend or tag
 * - [2026-11-05] type=feat - Candlestick price chart for the timeline tab (custom SVG, one <path> per color so thousands of 1-tick
 *   bars stay cheap). The plot area uses the same margins as the recharts charts around it (left 8 + 150 axis, right 24), so for
 *   tick / minute bars the x axis is the buy-evaluation chart's time domain and candles line up with the evaluation dots above.
 *   Daily / weekly / monthly bars use an index axis ending at the viewed day, whose bar is highlighted. Korean colors (up red,
 *   down blue), volume pane, buy/sell fills (vertical lines intraday, price lines on D/W/M), position price line, hover crosshair
 *   with OHLCV and change vs the previous close
 * - [2026-11-05] type=fix - Tick bars sit at their last trade with the median spacing as width (a pre-market gap stretched one bar)
 * - [2026-11-06] type=feat - Indicators (shared/indicators.ts, same formulas/periods as the bot): Bollinger and Ichimoku on the price
 *   pane, RSI / MACD / ADX panes; computed with the previous day's warm-up bars, drawn for the visible bars only
 * - [2026-11-06] type=feat - Generalized for the HTS-style chart tab: mode 'index' (evenly spaced bars for every bar kind) with wheel
 *   zoom / drag pan (follows the newest bar while live), price axis on the right with a last-price tag and a hover price tag,
 *   per-pane legends with values, more overlays (MA 5/20/60/120, VWAP) and panes (stochastic, Williams %R, MFI, OBV), a separator at
 *   each new KST day of intraday bars, trade marks placed by time on an index axis, onHover for an outside data panel. The
 *   timeline keeps mode 'time' with the left axis
 * - [2026-11-06] type=feat - (HtsH copy) indicator periods as a prop (default HTS_PARAMS), yearly bars, chart style candle / line / OHLC
 *   bars, drawing tools (horizontal line, trend line; click on the price pane), lines drawn in price/time so they survive zoom and pan
 * - [2026-11-06] type=feat - (HtsH) legends move to the right edge while the cursor is in the left half (they no longer cover the bars
 *   being read); buy / sell signal marks on the panes (red ▲ under the line = buy, blue ▼ over it = sell, rules in indicators.signals);
 *   new overlays Envelope / price channel / Parabolic SAR (dots) and panes CCI / ATR / ROC / TRIX / disparity / psychological line
 * - [2026-11-09] type=fix - ADX/DMI guide line at 20 with the MTS method (like the MTS), 25 with Wilder
 * - [2026-11-19] type=feat - Readability like the AutoBotH chart (user 2026-11-19): candles drawn on top of the context layers,
 *   Bollinger as a faint band with a dashed mid line (no upper / lower curves), Ichimoku cloud as a fill only (no span lines, no
 *   lagging span), MAs as a grey ramp (red / blue stay with the candles); legends always at the top left of each pane with colour
 *   chips and a halo (they no longer jump to the right edge); the hovered (else the last) bar's date, OHLC and change vs the
 *   previous close on the first legend line (was a separate data window). Text in the chart can no longer be selected (a drag
 *   selected and highlighted every label)
 * - [2026-11-20] type=feat - Pane 투자자 누적: cumulative net buying (shares) of 개인 / 외국인 / 기관 over the chosen 1 / 3 / 6 / 12
 *   months (props investor + invMonths), zero line, day / week / month / year bars only
 * - [2026-11-20] type=feat - Pane heights by drag (user 2026-11-20): a handle between the price and volume areas sets the volume share
 *   (volRatio / onVolRatio), one between the volume area and the indicator panes sets the indicator pane height (onOscHeight) - the
 *   price + volume area takes the rest; a double click on a handle goes back to the default. invNote: status text of the 투자자 누적
 *   pane while it has no data (loading / KIS error)
 * - [2026-11-21] type=feat - (user 2026-11-21) (1) each of 시 / 고 / 저 / 종 on the first legend line carries its change vs the
 *   reference close; (2) while hovering, the values of that bar are shown in a small box beside the vertical line in every pane
 *   (price overlays, volume, each indicator pane) - on the side with more room (right of the line in the left half, else left);
 *   the top-left legends then keep their names only; (3) prop `volume` (default on): the volume area can be switched off - the
 *   price pane takes its room, the handle and the volume legend go away
 * - [2026-11-21] type=feat - (user 2026-11-21) Volume is a pane of its own like the indicator panes: 가격 / 거래량 / RSI / MACD ...
 *   are separate boxes. Every pane has its own height (paneHeights / onPaneHeights; default oscHeight): the handle above a pane
 *   moves the border between it and the pane (or the price pane) above, a double click gives the pane its default height back;
 *   the price pane takes what is left (at least 120 px - panes shrink in proportion when the window is small). A small x at the
 *   top right of a pane removes it (onRemovePane). Replaces volRatio / onVolRatio / onOscHeight
 * - [2026-11-30] type=feat - props.priceLimits (user 2026-11-30, 상한가 구간 표시): runs of bars that closed at the daily upper / lower
 *   limit get a shaded band behind the candles with "상한가 / 하한가 <price>". Base of a day: minute / tick bars - the previous day's
 *   KRX close (its last bar starting by 15:30, not the NXT after-hours trades), today's from refClose (the official previous close);
 *   day bars - the previous bar's close
 * - [2026-11-30] type=feat - priceLimits takes a rule (user 2026-11-30: the index chart too): 'stock' (true), 'etf' (5 won tick),
 *   'futures' (KOSPI200 futures +/-8 %, a minute day's base = the last bar by 15:45) and 'index' (서킷브레이커 1단계 -8 %)
 * - [2026-11-30] type=perf - (user 2026-11-30: drawing slowed down) the name-tag placement (the costliest part of a redraw: every
 *   candidate box is tested against every candle and line) is kept while the layout is the same - visible bars, size, price scale,
 *   named lines - and only the values / widths are refreshed; a new trade no longer places the tags again. Day boundaries of the
 *   minute slots compare day numbers instead of two ISO strings per bar
 * - [2026-11-30] type=fix - The plot clip path id is unique per chart (useId). It was pc-clip-<L>-<R>, shared by every chart with the
 *   same margins in the page, so a chart got another (narrower) chart's clip: line name tags and candles at the right end were cut off
 * - [2026-11-30] type=feat - invUnit: unit shown after the 투자자 누적 pane's name (the index window's market values are 억원)
 * - [2026-11-30] type=feat - Pane 프로그램 (index window): program net buying 전체 / 비차익 / 차익 in 억원 - day..year bars summed over
 *   invMonths (props programDays), minute bars the day's running total at each bar end (props programMinutes); pgmNote while empty
 * - [2026-11-30] type=feat - Pane 등락 종목 (index window): rising / falling stock counts and their difference - minute bars from the
 *   day's samples (breadthMinutes), day..year bars the last recorded day in the bar (breadthDays); brdNote while empty
 * - [2026-11-30] type=feat - The app's market record as one prop (mkt: minutes of the day + recorded days, replaces breadthMinutes /
 *   breadthDays) for the panes 등락 종목 / 상한·하한 / 신고·신저 / ADR (20 recorded days, day..year bars) and, on minute bars, 투자자 누적 =
 *   today's recorded running totals (invP / invF / invO); mktNote while a pane of these has nothing to draw
 * - [2026-11-30] type=feat - Pane 베이시스 (props basisSpot: the KOSPI200 bars under the futures chart) and props.compare: another
 *   index drawn over the price as a dashed line, scaled so that it starts at the first visible bar's close (the tag shows its change
 *   since there)
 * - [2026-11-30] type=feat - Panes 증시자금 (props funds: 고객예탁금 / 신용융자 by day) and 거래대금 (props amounts: daily amounts summed
 *   per bar, drawn as bars); paneNotes: a note per pane key while it has nothing to draw
 */

import { useEffect, useId, useMemo, useRef, useState } from 'react';
import { samePeriod, type Bar, type ChartKind } from '../../../shared/price';
import { profileAt, useVolumeProfile, VolumeProfile } from '../../../bot/renderer/src/components/VolumeProfile';
import { indexBarLayout, placeLineLabels, placeNoteBox, stackLabelsRight, stackTagWidth, tagWidth, textW, type Box, type LabelLine, type PlacedLabel } from './lineLabels';
import { HTS_PARAMS, computeIndicators, investorCum, INV_MONTHS_LABEL, programCum, programIntraday, breadthDaily, breadthIntraday, adrDays, alignClose, sampleDaily, sampleIntraday, sumDaily, RECORD_PANES, type InvestorDayRow, type InvMonths, type ProgramDayRow, type ProgramMinuteRow, OSCILLATORS, signalLine, signals as signalsOf, type IndicatorKey, type IndicatorParams, type IndicatorSet, type Series } from '../../../shared/indicators';
import type { Trade } from '../../../shared/types';
import { fmtKstDateTime, fmtKstTime } from '../../../shared/time';
import { fmtInt } from '../lib';
import { LIMIT_LABEL, limitRuns, type LimitRule } from '../../../shared/order';

/** [2026-11-30] KST day number of an epoch ms (day boundaries without building date strings) */
const kstDayNo = (t: number) => Math.floor((t + 9 * 3600000) / 86400000);
/** [2026-11-30] fields of the app's market record (shared/market.ts BreadthMinute / BreadthDay) */
type MktField = 'up' | 'down' | 'flat' | 'upLimit' | 'downLimit' | 'newHigh' | 'newLow' | 'invP' | 'invF' | 'invO';
type MktVals = Partial<Record<MktField, number>>;

/** must match the ScatterChart margins + YAxis width in TimelineView */
export const PLOT_LEFT = 8 + 150;
export const PLOT_RIGHT = 24;
const TOP0 = 10;
/** [2026-12-18] header strip above the price pane (right-axis charts): two summary lines, top left, apart from the candles */
const HEAD_H = 24;
/** [2026-12-18] name strip at the top of each lower pane (right-axis charts): its values line, the plot below it */
const PANE_HEAD = 14;
const AXIS_H = 22;
const GAP = 8;
export const PRICE_PANE_H = 300;
export const OSC_PANE_H = 84;
/** smallest price pane / pane heights */
const MIN_PRICE_H = 120;
const MIN_PANE_H = 28;
const KST = 9 * 3600000;
const MIN_BARS = 10;

/** [2026-12-29] (user) one hue per period (theme tokens) instead of the grey ramp, apart from the candles (red / blue), Bollinger (grey),
 *  VWAP (violet) and 보유 평단 (orange) */
export const MA_COLORS: Record<number, string> = { 5: 'var(--ma-1)', 20: 'var(--ma-2)', 60: 'var(--ma-3)', 120: 'var(--ma-4)', 200: 'var(--ma-5)', 300: 'var(--ma-6)' };
/** [2026-12-12] the MA periods computed for this chart (params.maPeriods), ascending */
const maKeys = (S: IndicatorSet): number[] => (S.ma ? Object.keys(S.ma).map(Number).sort((a, b) => a - b) : []);
/** colours of the price-pane overlays (legend chips) - the lines themselves are styled by the .ind-* classes */
export const OVERLAY_COLOR = { bb: '#9ca3af', vwap: '#a78bfa', tenkan: '#f59e0b', kijun: '#10b981', env: '#2aa1c9', donchian: '#b07cf2' } as const;

/** [2026-11-19] reference close for the change of bar i: intraday = the last bar of the day before, otherwise the previous bar
 *  ([2026-12-23] or the bar's own official previous close `r`, KIS day bars) */
export function refCloseAt(bars: Bar[], i: number, intraday: boolean): number | undefined {
  const b = bars[i];
  if (!b) return undefined;
  // [2026-12-23] a KIS stock day bar carries its official previous close (기준가) - the change the watchlist / quote show
  if (!intraday) return b.r && b.r > 0 ? b.r : i > 0 ? bars[i - 1].c : undefined;
  const d0 = Math.floor((b.t + KST) / 86400000) * 86400000 - KST;
  for (let k = i - 1; k >= 0; k--) if (bars[k].t < d0) return bars[k].c;
  return undefined;
}

/** [2026-11-19] label of a bar: intraday "YYYY-MM-DD HH:MM" (tick: start ~ end time), D/W/M/Y the date */
function barWhen(b: Bar, kind: ChartKind): string {
  if (kind === 'tick' || kind === 'min') {
    const head = fmtKstDateTime(b.t).slice(0, kind === 'tick' ? 19 : 16);
    const when = kind === 'tick' && b.t2 && b.t2 !== b.t ? `${head} ~ ${fmtKstTime(b.t2)}` : head;
    return b.bad ? `${when} · 무효봉 (체결 누락)` : when;
  }
  if (kind === 'year') return `${fmtKstDateTime(b.t).slice(0, 4)}년`;
  if (kind === 'month') return fmtKstDateTime(b.t).slice(0, 7);
  return fmtKstDateTime(b.t).slice(0, 10) + (kind === 'week' ? ' 주' : '');
}
const tone = (v: number, ref: number | undefined) => (ref === undefined ? '' : v > ref ? 'pc-legend-up' : v < ref ? 'pc-legend-dn' : '');
const signedPct = (v: number, ref: number) => `${v >= ref ? '+' : ''}${(((v - ref) / ref) * 100).toFixed(2)}%`;

/** [2026-11-29] slope of a trend line (user): the change from its left end to its right end, the bars between them and the
 *  change per bar - '+1.25% / 12봉 (봉당 +0.104%)'. Zoom does not change it (a screen angle would). `n` = bars between the ends
 *  (0 / unknown: the total change only) */
/** [2026-11-29] angle of a trend line as drawn on the screen (user: '15°', '-25°'): left end -> right end, up = positive.
 *  Screen pixels: (x1, y1) - (x2, y2) with y growing downwards. It follows the zoom (the same line is steeper on a narrower view) */
export function angleText(x1: number, y1: number, x2: number, y2: number): string {
  const [ax, ay, bx, by] = x1 <= x2 ? [x1, y1, x2, y2] : [x2, y2, x1, y1];
  if (![ax, ay, bx, by].every(Number.isFinite) || (ax === bx && ay === by)) return '';
  const deg = Math.round((Math.atan2(ay - by, bx - ax) * 180) / Math.PI);
  return `${deg === 0 ? 0 : deg}°`;
}

export function slopeText(l: { t1: number; p1: number; t2: number; p2: number }, n: number | null): string {
  const [a, b] = l.t1 <= l.t2 ? [l.p1, l.p2] : [l.p2, l.p1];
  if (!(a > 0) || !Number.isFinite(b)) return '';
  const total = ((b - a) / a) * 100;
  const sign = (v: number) => (v >= 0 ? '+' : '');
  const head = `${sign(total)}${total.toFixed(2)}%`;
  if (!n || n <= 0) return head;
  const per = total / n;
  return `${head} / ${n}봉 (봉당 ${sign(per)}${per.toFixed(Math.abs(per) < 0.1 ? 3 : 2)}%)`;
}

interface Props {
  bars: Bar[];
  /** previous-day bars for MA lines / Ichimoku (not drawn) */
  warm?: Bar[];
  /** the bot's warm-up window for its own indicators (not drawn) */
  warmBot?: Bar[];
  kind: ChartKind;
  /** minutes per bar (min) - used for the candle width in time mode */
  n: number;
  indicators: IndicatorKey[];
  trades: Trade[];
  /** open position price (horizontal line) */
  buyPrice?: number;
  /** [2026-11-23] previous trading day's close when the bars do not hold that day (tick / minute charts) */
  refClose?: number;
  /** YYYYMMDD of the viewed day (highlighted on D/W/M) */
  date: string;
  /** 'time': x = time domain (timeline, intraday); 'index': evenly spaced bars. Default: time for tick/min, index otherwise */
  mode?: 'time' | 'index';
  /** time mode: x domain shared with the evaluation charts (null = fit the bars) */
  domain?: [number, number] | null;
  xTicks?: number[];
  /** plot margins and price axis side (timeline: left axis 158 / 24) */
  left?: number;
  right?: number;
  axis?: 'left' | 'right';
  /** total height; default = 300 + one pane per oscillator */
  height?: number;
  market?: MarketSelection;
  oscHeight?: number;
  /** index mode: wheel zoom + drag pan */
  interactive?: boolean;
  /** floating OHLC/indicator tooltip (off when the page shows its own data panel) */
  tooltip?: boolean;
  /** hovered bar index (null = none); left = the cursor is in the left half of the plot */
  onHover?: (i: number | null, left?: boolean) => void;
  /** buy (red ▲) / sell (blue ▼) marks on the indicator panes (default on) */
  signals?: boolean;
  /** [2026-11-24] name tag on each price-pane indicator line (MA5, VWAP, ...) where it covers nothing (default off) */
  lineLabels?: boolean;
  /** indicator periods (default HTS_PARAMS) */
  params?: IndicatorParams;
  /** chart style */
  style?: 'candle' | 'line' | 'ohlc';
  /** horizontal price lines drawn by the user */
  hlines?: number[];
  onAddHline?: (price: number) => void;
  /** [2026-11-23] index mode: the first view shows the bar holding this time (epoch ms) at about 3/4 of the width (null view) */
  focusT?: number;
  /** [2026-11-23] alert marks: a bell above the bar holding time t (epoch ms) */
  /** `note` [2026-11-28]: lines written in a box beside the bell (why the alert was raised) */
  alerts?: { t: number; id: string; title: string; note?: string[] }[];
  onAlertClick?: (id: string) => void;
  /** trend lines drawn by the user (bar time / price pairs) */
  tlines?: { t1: number; p1: number; t2: number; p2: number }[];
  onAddTline?: (l: { t1: number; p1: number; t2: number; p2: number }) => void;
  /** drawing tool: 'hline' = click adds a horizontal line, 'tline' = click twice for a trend line */
  tool?: 'none' | 'hline' | 'tline';
  /** daily investor net buying (pane 'investor') and its cumulative window in months */
  investor?: InvestorDayRow[];
  invMonths?: InvMonths;
  /** shown in the 투자자 누적 pane while it has nothing to draw */
  invNote?: string;
  /** [2026-11-30] unit after the 투자자 누적 pane's name, e.g. '억원' */
  invUnit?: string;
  /** [2026-11-30] program net buying (pane 'program', 억원): daily rows for day..year bars, the day's minute totals for minute bars */
  programDays?: ProgramDayRow[];
  programMinutes?: ProgramMinuteRow[];
  /** shown in the 프로그램 pane while it has nothing to draw */
  pgmNote?: string;
  /** [2026-11-30] the app's market record (index window): the session day's minutes and the recorded days */
  mkt?: { minutes: ({ t: number } & MktVals)[]; days: ({ date: string } & MktVals)[] };
  /** shown in a market pane (등락 종목 / 상한·하한 / 신고·신저 / ADR) while it has nothing to draw */
  mktNote?: string;
  /** [2026-11-30] the spot bars for pane 'basis' (futures chart minus these) */
  basisSpot?: Bar[];
  /** [2026-11-30] a comparison line over the price (another index, same bar size) */
  compare?: { name: string; bars: Bar[] };
  /** [2026-11-30] 증시자금 days (억원) and daily traded amounts (억원) */
  funds?: { date: string; deposit: number; credit: number }[];
  amounts?: { date: string; amount: number }[];
  /** [2026-11-30] shade the bars that closed at the daily upper / lower limit: true / 'stock', or the rule of an ETF / futures / index */
  priceLimits?: boolean | LimitRule;
  /** [2026-11-30] a note per pane key, shown while that pane has nothing to draw */
  paneNotes?: Partial<Record<IndicatorKey, string>>;
  /** heights (px) of the panes under the price pane by key ('volume' or an indicator key); a pane without one gets the default */
  paneHeights?: Record<string, number>;
  /** [2026-11-28] bars shown before the user zooms: this many wheel steps out of the default (each x 1.15) */
  defaultZoomSteps?: number;
  /** [2026-11-28] bars shown before the user zooms (a zoom carried over from another chart); wins over defaultZoomSteps */
  viewCount?: number;
  /** the bar count after a wheel zoom; 0 = back to the default (double click) */
  onViewCount?: (count: number) => void;
  /** [2026-11-29] the user panned / zoomed to the oldest loaded bar: the owner may load earlier bars (asked once per oldest bar).
   *  Bars put in front keep the view where it is */
  onReachStart?: () => void;
  /** a handle was dragged (or double clicked = that key removed): the new heights */
  onPaneHeights?: (h: Record<string, number>) => void;
  /** the x of a pane was clicked ('volume' or an indicator key) */
  onRemovePane?: (key: string) => void;
  /** volume pane under the price pane (default on) */
  volume?: boolean;
  /** [2026-11-30] decimals of prices shown as text (axis, tags, OHLC, tooltip); 0 = whole won (default). Index charts: 2 */
  priceDigits?: number;
  /** [2026-11-30] hover crosshair lines + price tag (default on) */
  crosshair?: boolean;
}

function niceTicks(lo: number, hi: number, count = 5): number[] {
  if (!(hi > lo)) return [lo];
  const raw = (hi - lo) / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) || raw;
  const out: number[] = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) out.push(+v.toFixed(6));
  return out;
}

const iso = (t: number) => new Date(t + KST).toISOString();
function fmtDay(t: number, kind: ChartKind, withYear: boolean): string {
  const s = iso(t);
  if (kind === 'month') return s.slice(0, 7);
  if (kind === 'year') return s.slice(0, 4);
  return withYear ? s.slice(2, 10) : s.slice(5, 10);
}

const ok = (v: number | undefined): v is number => v !== undefined && v === v && Number.isFinite(v);

/** polyline with gaps at NaN */
function line(pts: [number, number | undefined][], sy: (v: number) => number): string {
  let d = '';
  let pen = false;
  for (const [x, v] of pts) {
    if (!ok(v)) {
      pen = false;
      continue;
    }
    d += `${pen ? 'L' : 'M'}${x.toFixed(1)} ${sy(v).toFixed(1)}`;
    pen = true;
  }
  return d;
}

/** cloud polygons between two series, split where the leading span changes (up = a >= b) */
function cloud(pts: { x: number; a: number; b: number }[], sy: (v: number) => number): { up: string; dn: string } {
  let up = '';
  let dn = '';
  let run: typeof pts = [];
  const flush = () => {
    if (run.length > 1) {
      const d =
        'M' +
        run.map((p) => `${p.x.toFixed(1)} ${sy(p.a).toFixed(1)}`).join('L') +
        'L' +
        [...run].reverse().map((p) => `${p.x.toFixed(1)} ${sy(p.b).toFixed(1)}`).join('L') +
        'Z';
      if (run[0].a >= run[0].b) up += d;
      else dn += d;
    }
    run = [];
  };
  for (const p of pts) {
    if (!ok(p.a) || !ok(p.b)) {
      flush();
      continue;
    }
    if (run.length && run[run.length - 1].a >= run[run.length - 1].b !== p.a >= p.b) {
      const last = run[run.length - 1];
      flush();
      run = [last];
    }
    run.push(p);
  }
  flush();
  return { up, dn };
}

const oscOf = (indicators: IndicatorKey[]) => OSCILLATORS.filter((k) => indicators.includes(k));

export function chartHeight(indicators: IndicatorKey[], oscH = OSC_PANE_H): number {
  return PRICE_PANE_H + oscOf(indicators).length * (oscH + GAP);
}

interface PaneLine {
  cls?: string;
  color?: string;
  /** [2026-12-12] (user) line thickness (x the normal .ind-line width), MA lines only */
  w?: number;
  d: string;
}
interface Legend {
  label: string;
  color?: string;
  value?: number;
  digits?: number;
}

/** per-pane config: range, guide lines, lines, legend values at bar i */
function paneOf(key: IndicatorKey, S: IndicatorSet, P: IndicatorParams, invMonths: InvMonths = 3, invUnit = '', intraday = false) {
  switch (key) {
    case 'funds':
      return { label: '증시자금 (억원)', fixed: null, guides: [], series: S.funds ? [{ s: S.funds.deposit, cls: 'ind-fund-dep', name: '고객예탁금' }, { s: S.funds.credit, cls: 'ind-fund-cr', name: '신용융자' }] : [] };
    case 'amount':
      return { label: '거래대금 (억원)', fixed: null, min: 0, guides: [], hist: S.amount, series: S.amount ? [{ s: S.amount, cls: 'ind-amt', name: '거래대금' }] : [] };
    case 'basis':
      return { label: '베이시스 (선물 - 코스피200)', fixed: null, guides: [0], series: S.basis ? [{ s: S.basis, cls: 'ind-main', name: '베이시스' }] : [] };
    case 'limits':
      return {
        label: intraday ? '상한가 · 하한가 수 (오늘)' : '상한가 · 하한가 수',
        fixed: null,
        min: 0,
        guides: [],
        series: S.limits ? [{ s: S.limits.up, cls: 'ind-br-up', name: '상한' }, { s: S.limits.down, cls: 'ind-br-down', name: '하한' }] : [],
      };
    case 'highlow':
      return {
        label: intraday ? '신고가 · 신저가 수 (오늘)' : '신고가 · 신저가 수',
        fixed: null,
        min: 0,
        guides: [],
        series: S.highlow ? [{ s: S.highlow.high, cls: 'ind-br-up', name: '신고가' }, { s: S.highlow.low, cls: 'ind-br-down', name: '신저가' }] : [],
      };
    case 'adr':
      return { label: 'ADR 등락비율 (20일)', fixed: null, guides: [75, 100, 120], series: S.adr ? [{ s: S.adr, cls: 'ind-main', name: 'ADR' }] : [] };
    case 'breadth':
      return {
        label: intraday ? '등락 종목 수 (오늘)' : '등락 종목 수',
        fixed: null,
        guides: [0],
        series: S.breadth
          ? [{ s: S.breadth.up, cls: 'ind-br-up', name: '상승' }, { s: S.breadth.down, cls: 'ind-br-down', name: '하락' }, { s: S.breadth.net, cls: 'ind-br-net', name: '차이' }]
          : [],
      };
    case 'program':
      return {
        label: intraday ? '프로그램 오늘 누계 (억원)' : `프로그램 누적 ${INV_MONTHS_LABEL[invMonths]} (억원)`,
        fixed: null,
        guides: [0],
        series: S.program
          ? [{ s: S.program.whole, cls: 'ind-pg-whole', name: '전체' }, { s: S.program.nabt, cls: 'ind-pg-nabt', name: '비차익' }, { s: S.program.arbt, cls: 'ind-pg-arbt', name: '차익' }]
          : [],
      };
    case 'investor':
      return {
        label: intraday ? `투자자 오늘 누계${invUnit ? ` (${invUnit})` : ''}` : `투자자 누적 ${INV_MONTHS_LABEL[invMonths]}${invUnit ? ` (${invUnit})` : ''}`,
        fixed: null,
        guides: [0],
        series: S.investor
          ? [{ s: S.investor.person, cls: 'ind-inv-person', name: '개인' }, { s: S.investor.foreign, cls: 'ind-inv-foreign', name: '외국인' }, { s: S.investor.institution, cls: 'ind-inv-inst', name: '기관' }]
          : [],
      };
    case 'rsi':
      return { label: `RSI(${P.rsiPeriod},${P.rsiSignal})`, fixed: [0, 100] as [number, number], guides: [30, 70], series: S.rsi ? [{ s: S.rsi.rsi, cls: 'ind-main', name: 'RSI' }, { s: S.rsi.signal, cls: 'ind-signal', name: '시그널' }] : [] };
    case 'adx':
      return { label: `ADX/DMI(${P.adxPeriod})`, fixed: null, min: 0, guides: [P.adxMethod === 'wilder' ? 25 : 20], series: S.adx ? [{ s: S.adx.diPlus, cls: 'ind-di-plus', name: 'DI+' }, { s: S.adx.diMinus, cls: 'ind-di-minus', name: 'DI-' }, { s: S.adx.adx, cls: 'ind-main', name: 'ADX' }] : [] };
    case 'macd':
      return { label: `MACD(${P.macdFast},${P.macdSlow},${P.macdSignal})`, fixed: null, symmetric: true, guides: [0], hist: S.macd?.hist, series: S.macd ? [{ s: S.macd.macd, cls: 'ind-main', name: 'MACD' }, { s: S.macd.signal, cls: 'ind-signal', name: '시그널' }] : [] };
    case 'stoch':
      return { label: `Stoch(${P.stochK},${P.stochD})`, fixed: [0, 100] as [number, number], guides: [20, 80], series: S.stoch ? [{ s: S.stoch.k, cls: 'ind-main', name: '%K' }, { s: S.stoch.d, cls: 'ind-signal', name: '%D' }] : [] };
    case 'williams':
      return { label: `Williams %R(${P.williamsR},${P.williamsD})`, fixed: [-100, 0] as [number, number], guides: [-80, -20], series: S.williams ? [{ s: S.williams.r, cls: 'ind-main', name: '%R' }, { s: S.williams.d, cls: 'ind-signal', name: '%D' }] : [] };
    case 'mfi':
      return { label: `MFI(${P.mfiPeriod})`, fixed: [0, 100] as [number, number], guides: [20, 80], series: S.mfi ? [{ s: S.mfi, cls: 'ind-main', name: 'MFI' }] : [] };
    case 'obv':
      return { label: `OBV (MA ${P.obvMa})`, fixed: null, guides: [], series: S.obv ? [{ s: S.obv.obv, cls: 'ind-main', name: 'OBV' }, { s: S.obv.ma, cls: 'ind-signal', name: 'MA' }] : [] };
    case 'cci':
      return { label: `CCI(${P.cciPeriod})`, fixed: null, guides: [-100, 100], series: S.cci ? [{ s: S.cci, cls: 'ind-main', name: 'CCI' }] : [] };
    case 'atr':
      return { label: `ATR(${P.atrPeriod})`, fixed: null, min: 0, guides: [], series: S.atr ? [{ s: S.atr, cls: 'ind-main', name: 'ATR' }] : [] };
    case 'roc':
      return { label: `ROC(${P.rocPeriod},${P.rocSignal})`, fixed: null, guides: [0], series: S.roc ? [{ s: S.roc.roc, cls: 'ind-main', name: 'ROC' }, { s: S.roc.signal, cls: 'ind-signal', name: '시그널' }] : [] };
    case 'trix':
      return { label: `TRIX(${P.trixPeriod},${P.trixSignal})`, fixed: null, guides: [0], series: S.trix ? [{ s: S.trix.trix, cls: 'ind-main', name: 'TRIX' }, { s: S.trix.signal, cls: 'ind-signal', name: '시그널' }] : [] };
    case 'disparity':
      return { label: `이격도(${P.disparity})`, fixed: null, guides: [100], series: S.disparity ? [{ s: S.disparity, cls: 'ind-main', name: '이격도' }] : [] };
    case 'psy':
      return { label: `심리도(${P.psyPeriod})`, fixed: [0, 100] as [number, number], guides: [25, 75], series: S.psy ? [{ s: S.psy, cls: 'ind-main', name: '심리도' }] : [] };
    default:
      return { label: key, fixed: null, guides: [], series: [] };
  }
}

const fmtNum = (v: number | undefined, d = 1) => {
  if (!ok(v)) return '-';
  if (Math.abs(v) >= 100000) return Math.round(v).toLocaleString('ko-KR');
  return v.toLocaleString('ko-KR', { maximumFractionDigits: d, minimumFractionDigits: d });
};

export function PriceChart(props: Props) {
  const { bars, warm = [], warmBot = [], kind, n, indicators, trades, buyPrice, date, xTicks = [], interactive = false, tooltip = true, onHover } = props;
  const P = props.params ?? HTS_PARAMS;
  const pd = props.priceDigits ?? 0;
  // [2026-11-30] one clip path per chart: the id was pc-clip-<L>-<R>, the same for every chart with the same margins (chart window,
  // index window, rebound panels, the bot views) - the page used the first one's size, so a wider chart cut its right part off
  const clipId = `hpc-clip-${useId().replace(/[^a-zA-Z0-9_-]/g, '')}`;
  /** a price as text: whole won, or `pd` decimals (index values) */
  const fp = (v: number) => (pd ? v.toLocaleString('ko-KR', { minimumFractionDigits: pd, maximumFractionDigits: pd }) : fmtInt(v));
  const chartStyle = props.style ?? 'candle';
  const showSignals = props.signals ?? true;
  const intraday = kind === 'tick' || kind === 'min';
  // [2026-11-23] previous trading day's close - the reference line of tick / minute charts
  // [2026-11-30] the newest day is today: the quote's previous close (KIS stck_sdpr = the KRX base price the quote / watch list
  // windows count the change from) comes first - the last bar of the day before is the 20:00 NXT print for an NXT symbol
  // (로보티즈: bars 304,000 vs base 302,500 -> the tag said +3.62 %, the quote +4.13 %)
  const lastDayN = bars.length ? Math.floor((bars[bars.length - 1].t + KST) / 86400000) : NaN;
  const quoteRef = props.refClose && props.refClose > 0 && lastDayN === Math.floor((Date.now() + KST) / 86400000) ? props.refClose : undefined;
  const refPrice = intraday ? (quoteRef ?? refCloseAt(bars, bars.length - 1, true) ?? (warm.length ? warm[warm.length - 1].c : undefined) ?? props.refClose) : undefined;
  const mode = props.mode ?? (intraday ? 'time' : 'index');
  const axis = props.axis ?? 'left';
  // [2026-12-18] right-axis charts keep the bar / indicator summary in a strip of its own above the price pane (user)
  const TOP = axis === 'right' ? TOP0 + HEAD_H : TOP0;
  const paneHead = (h: number) => (axis === 'right' && h >= 40 ? PANE_HEAD : 0);
  // [2026-11-20] live values while a pane handle is dragged (committed through onVolRatio / onOscHeight on release)
  const [liveH, setLiveH] = useState<Record<string, number> | null>(null);
  const oscH = props.oscHeight ?? OSC_PANE_H;
  const showVol = props.volume ?? true;
  const height = props.height ?? chartHeight(indicators, oscH);
  const L = props.left ?? PLOT_LEFT;
  const R = props.right ?? PLOT_RIGHT;

  const ref = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(0);
  const [hover, setHover] = useState<number | null>(null);
  const [hoverY, setHoverY] = useState<number | null>(null);
  const [marketY, setMarketY] = useState<number | null>(null); // [2027-01-01] mouse height inside the 차트+지수 rows
  /** index mode viewport: last visible index (exclusive) + bar count; null = follow the newest bars */
  const [view, setView] = useState<{ end: number; count: number } | null>(null);
  const drag = useRef<{ x: number; end: number; count: number; slot: number } | null>(null);
  const downAt = useRef<{ x: number; y: number } | null>(null);
  /** first point of a trend line being drawn */
  const [pending, setPending] = useState<{ t: number; p: number } | null>(null);
  const tool = props.tool ?? 'none';
  useEffect(() => setPending(null), [tool]);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setWidth(el.clientWidth));
    ro.observe(el);
    setWidth(el.clientWidth);
    return () => ro.disconnect();
  }, []);

  const marketH = props.market ? Math.min(420, Math.floor(height * 0.45)) : 0;
  const osc = oscOf(indicators);
  const W = Math.max(10, width - L - R);
  // [2026-11-21] panes under the price pane: volume (when on), then one per indicator - each with its own height
  const paneKeys: string[] = [...(showVol ? ['volume'] : []), ...osc];
  const inner = height - marketH - TOP - AXIS_H;
  const hmap = liveH ?? props.paneHeights ?? {};
  const defH = (k: string) => (k === 'volume' ? Math.min(oscH, Math.round(inner * 0.2)) : oscH);
  let hs = paneKeys.map((k) => Math.max(MIN_PANE_H, hmap[k] ?? defH(k)));
  const room = Math.max(paneKeys.length * 16, inner - Math.min(MIN_PRICE_H, inner * 0.45) - paneKeys.length * GAP);
  const sumH = hs.reduce((a, b) => a + b, 0);
  if (sumH > room) hs = hs.map((v) => (v * room) / sumH); // a small window: every pane gives way in proportion
  const priceH = inner - hs.reduce((a, b) => a + b + GAP, 0);
  const paneTop = (j: number) => TOP + priceH + GAP + hs.slice(0, j).reduce((a, b) => a + b + GAP, 0);
  const vOff = showVol ? 1 : 0;
  const volTop = showVol ? paneTop(0) : TOP + priceH;
  const volH = showVol ? hs[0] : 0;
  const oscTop = (j: number) => paneTop(j + vOff);
  const oscHt = (j: number) => hs[j + vOff];
  const bottom = marketH + (paneKeys.length ? paneTop(paneKeys.length - 1) + hs[paneKeys.length - 1] : TOP + priceH);
  const shift = indicators.includes('ichimoku') ? P.ichiShift : 0;
  const defaultCount = Math.max(MIN_BARS, Math.floor(W / (interactive ? 8 : 7)) - shift);

  // indicators over warm-up + bars (recomputed only when the data or the selection changes)
  const invMonths = props.invMonths ?? 3;
  const S = useMemo(() => {
    const s = computeIndicators(bars, indicators, { warm, warmBot }, P, intraday);
    if (indicators.includes('investor')) {
      if (intraday && props.mkt?.minutes.length) {
        const m = sampleIntraday(bars, props.mkt.minutes, ['invP', 'invF', 'invO'] as const);
        if (m.invP.some((v) => !Number.isNaN(v))) s.investor = { person: m.invP, foreign: m.invF, institution: m.invO, start: '' };
      } else if (!intraday && props.investor?.length) s.investor = investorCum(bars, props.investor, invMonths);
    }
    if (indicators.includes('program')) {
      if (intraday && props.programMinutes?.length) s.program = programIntraday(bars, props.programMinutes);
      else if (!intraday && props.programDays?.length) s.program = programCum(bars, props.programDays, invMonths);
    }
    const mk = props.mkt;
    if (!intraday && indicators.includes('funds') && props.funds?.length) {
      const v = sampleDaily(bars, props.funds, ['deposit', 'credit'] as const);
      s.funds = { deposit: v.deposit, credit: v.credit };
    }
    if (!intraday && indicators.includes('amount') && props.amounts?.length) s.amount = sumDaily(bars, props.amounts, 'amount');
    if (mk && indicators.some((k) => RECORD_PANES.includes(k))) {
      const rows = intraday ? mk.minutes : mk.days;
      const pick = <F extends MktField>(f: readonly F[]) => (intraday ? sampleIntraday(bars, mk.minutes, f) : sampleDaily(bars, mk.days, f));
      const any = (a: Series) => a.some((v) => !Number.isNaN(v));
      if (rows.length && indicators.includes('breadth')) s.breadth = intraday ? breadthIntraday(bars, mk.minutes) : breadthDaily(bars, mk.days);
      if (rows.length && indicators.includes('limits')) {
        const v = pick(['upLimit', 'downLimit'] as const);
        if (any(v.upLimit) || any(v.downLimit)) s.limits = { up: v.upLimit, down: v.downLimit };
      }
      if (rows.length && indicators.includes('highlow')) {
        const v = pick(['newHigh', 'newLow'] as const);
        if (any(v.newHigh) || any(v.newLow)) s.highlow = { high: v.newHigh, low: v.newLow };
      }
      if (!intraday && indicators.includes('adr')) {
        const a = adrDays(mk.days, 20);
        if (a.length) s.adr = sampleDaily(bars, a, ['adr'] as const).adr;
      }
    }
    if (indicators.includes('basis') && props.basisSpot?.length) {
      const sp = alignClose(bars, props.basisSpot, intraday);
      s.basis = bars.map((b, i) => b.c - sp[i]);
    }
    return s;
  }, [bars, warm, warmBot, indicators, intraday, P, props.investor, invMonths, props.programDays, props.programMinutes, props.mkt, props.basisSpot, props.funds, props.amounts]);
  // [2026-11-30] the comparison index's closes at each bar
  const cmpClose = useMemo(() => (props.compare?.bars.length ? alignClose(bars, props.compare.bars, intraday) : null), [bars, props.compare, intraday]);

  // viewport: follow the newest bar unless the user zoomed/panned away from it
  const vp = useMemo(() => {
    const base = props.viewCount && props.viewCount > 0 ? props.viewCount : Math.round(defaultCount * Math.pow(1.15, props.defaultZoomSteps || 0));
    const count = Math.min(bars.length, Math.max(MIN_BARS, view?.count ?? base));
    let end = view ? Math.min(bars.length, Math.max(Math.min(count, bars.length), view.end)) : bars.length;
    // [2026-11-23] focusT: the bar at that time sits at about 3/4 of the plot until the user zooms / pans
    if (!view && props.focusT !== undefined) {
      let fi = bars.findIndex((b) => b.t > props.focusT!);
      fi = fi < 0 ? bars.length - 1 : Math.max(0, fi - 1);
      end = Math.min(bars.length, Math.max(count, fi + 1 + Math.floor(count / 4)));
    }
    return { start: Math.max(0, end - count), end, count };
  }, [view, bars, defaultCount, props.focusT, props.viewCount, props.defaultZoomSteps]);

  // [2026-12-29] (user) every bar kind: on minute charts the tags lay over the candles
  const reserveTags = mode === 'index' && !!props.lineLabels
    && !!(S.ma || S.bb || S.vwap || S.env || S.donchian || S.ichimoku || cmpClose);
  const labelWidth = reserveTags && vp.count ? Math.max(
    stackTagWidth([{ name: '볼린저 중', value: fp(bars[vp.end - 1].c) }, { name: 'MA200', value: fp(bars[vp.end - 1].c * 1.1) }]).w,
    props.compare ? tagWidth(props.compare.name, '+100.00%') : 0,
  ) : 0;
  const { slot, barRight } = indexBarLayout(W, vp.count, shift, interactive ? 0 : Math.min(defaultCount, 40), labelWidth);

  const model = useMemo(() => {
    if (!bars.length || width <= 0) return null;
    type Slot = { b: Bar; i: number; x: number; w: number; prevClose?: number };
    const slots: Slot[] = [];
    let d0 = 0;
    let d1 = 1;
    let highlight: { x: number; w: number } | null = null;
    let step = 6;
    const dayLines: number[] = [];

    if (mode === 'time') {
      const end = (i: number) => (kind === 'min' ? bars[i].t + n * 60000 : i + 1 < bars.length ? bars[i + 1].t : (bars[i].t2 ?? bars[i].t) + 1000);
      [d0, d1] = props.domain && props.domain[1] > props.domain[0] ? props.domain : [bars[0].t, end(bars.length - 1)];
      const sx = (t: number) => L + ((t - d0) / (d1 - d0)) * W;
      if (kind === 'min') {
        step = sx(d0 + n * 60000) - sx(d0);
        bars.forEach((b, i) => {
          const e = end(i);
          if (e < d0 || b.t > d1) return;
          const x0 = sx(b.t);
          const x1 = sx(e);
          slots.push({ b, i, x: (x0 + x1) / 2, w: Math.max(1, (x1 - x0) * 0.7), prevClose: bars[i].r || (i > 0 ? bars[i - 1].c : undefined) });
        });
      } else {
        // tick bars cover uneven time: each candle sits at its last trade, width = median spacing
        const at = (b: Bar) => b.t2 ?? b.t;
        const vis = bars.map((b, i) => ({ b, i })).filter(({ b }) => at(b) >= d0 && b.t <= d1);
        const gaps = vis.slice(1).map(({ b }, j) => sx(at(b)) - sx(at(vis[j].b))).sort((a, b) => a - b);
        step = gaps.length ? gaps[Math.floor(gaps.length / 2)] : 6;
        const w = Math.max(1, Math.min(12, step * 0.8));
        for (const { b, i } of vis) slots.push({ b, i, x: sx(at(b)), w, prevClose: bars[i].r || (i > 0 ? bars[i - 1].c : undefined) });
      }
    } else {
      const { start, end } = vp;
      step = slot;
      for (let i = start; i < end; i++) {
        const x = L + barRight - slot * (end - i - 0.5);
        slots.push({ b: bars[i], i, x, w: Math.max(1, Math.min(24, slot * 0.7)), prevClose: bars[i].r || (i > 0 ? bars[i - 1].c : undefined) });
        if (!intraday && samePeriod(kind, bars[i].t, date)) highlight = { x: x - slot / 2, w: slot };
        if (intraday && i > start && kstDayNo(bars[i].t) !== kstDayNo(bars[i - 1].t)) dayLines.push(x - slot / 2);
      }
    }
    if (!slots.length) return { empty: true as const };

    const lastSlot = slots[slots.length - 1];
    // [2026-12-24] the leading slots inside the plot only (with line tags the strip is the tag column: the rest is past the axis and
    // must not stretch the price scale) - one slot past the edge keeps the cloud running to the axis
    const futureIdx = lastSlot.i === bars.length - 1 && shift
      ? Array.from({ length: shift }, (_, k) => ({ x: lastSlot.x + step * (k + 1), idx: bars.length + k })).filter((f, k) => k === 0 || f.x - step <= L + W)
      : [];

    // ---- price y scale ----
    let lo = Infinity;
    let hi = -Infinity;
    let vMax = 0;
    const take = (v: number | undefined) => {
      if (ok(v)) {
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
    };
    const maP = maKeys(S); // [2026-12-12] (Antigravity) once, not per bar
    for (const s of slots) {
      take(s.b.l);
      take(s.b.h);
      vMax = Math.max(vMax, s.b.v);
      if (S.bb) (take(S.bb.upper[s.i]), take(S.bb.lower[s.i]));
      if (S.ichimoku) (take(S.ichimoku.senkouA[s.i]), take(S.ichimoku.senkouB[s.i]), take(S.ichimoku.kijun[s.i]));
      for (const p of maP) take(S.ma![p][s.i]);
      if (S.vwap) take(S.vwap[s.i]);
      if (S.env) (take(S.env.upper[s.i]), take(S.env.lower[s.i]));
      if (S.donchian) (take(S.donchian.upper[s.i]), take(S.donchian.lower[s.i]));
      if (S.sar) take(S.sar.sar[s.i]);
    }
    if (S.ichimoku) for (const f of futureIdx) (take(S.ichimoku.senkouA[f.idx]), take(S.ichimoku.senkouB[f.idx]));
    // [2026-11-30] comparison line: the other index scaled to this chart's close at the first visible bar both have
    const cmpBase = cmpClose ? slots.find((s) => ok(cmpClose[s.i]) && s.b.c > 0) : undefined;
    const cmpAt = (i: number) => (cmpClose && cmpBase && ok(cmpClose[i]) ? (cmpClose[i] / cmpClose[cmpBase.i]) * cmpBase.b.c : NaN);
    if (cmpBase) for (const s of slots) take(cmpAt(s.i));
    const t0 = slots[0].b.t;
    const t1 = (lastSlot.b.t2 ?? lastSlot.b.t) + (kind === 'min' ? n * 60000 : 1000);
    const inRange = (t: number) => (mode === 'time' ? t >= d0 && t <= d1 : !intraday || (t >= t0 && t <= t1));
    const marks = trades.filter((t) => Number.isFinite(t.price) && t.price > 0 && inRange(t.ts));
    for (const t of marks) take(t.price);
    if (buyPrice && buyPrice > 0 && buyPrice > lo * 0.8 && buyPrice < hi * 1.2) take(buyPrice);
    if (refPrice && refPrice > 0 && refPrice > lo * 0.85 && refPrice < hi * 1.15) take(refPrice);
    const pad = (hi - lo) * 0.06 || hi * 0.01 || 1;
    lo -= pad;
    hi += pad;
    const sy = (p: number) => TOP + ((hi - p) / (hi - lo)) * priceH;
    const py = (y: number) => hi - ((y - TOP) / priceH) * (hi - lo);
    const sv = (v: number) => volTop + volH - (vMax > 0 ? (v / vMax) * (volH - paneHead(volH)) : 0);

    // x of a trade time: time mode -> scale; index mode -> the bar holding it
    const xOfTime = (t: number): number | null => {
      if (mode === 'time') return L + ((t - d0) / (d1 - d0)) * W;
      let best: (typeof slots)[number] | null = null;
      for (const s of slots) if (s.b.t <= t) best = s;
      return best ? best.x : null;
    };

    // ---- candles ----
    let upW = '';
    let dnW = '';
    let upB = '';
    let dnB = '';
    let upV = '';
    let dnV = '';
    // [2026-12-22] tick bars of the bot's file marked invalid (r009: prints missed across the bar's boundary) - grey candles
    let badW = '';
    let badB = '';
    for (const s of slots) {
      const { b, x, w } = s;
      const up = b.c >= b.o;
      const wick = `M${x.toFixed(1)} ${sy(b.h).toFixed(1)}V${sy(b.l).toFixed(1)}`;
      const yTop = sy(Math.max(b.o, b.c));
      const bh = Math.max(1, sy(Math.min(b.o, b.c)) - yTop);
      const body = `M${(x - w / 2).toFixed(1)} ${yTop.toFixed(1)}h${w.toFixed(1)}v${bh.toFixed(1)}h${(-w).toFixed(1)}Z`;
      const vy = sv(b.v);
      const vol = showVol && b.v > 0 ? `M${(x - w / 2).toFixed(1)} ${vy.toFixed(1)}h${w.toFixed(1)}V${(volTop + volH).toFixed(1)}h${(-w).toFixed(1)}Z` : '';
      if (chartStyle === 'ohlc') {
        // OHLC bar: high-low line, open tick left, close tick right (drawn as "wick" paths)
        const tw = Math.max(1.5, w / 2);
        const bar = `${wick}M${(x - tw).toFixed(1)} ${sy(b.o).toFixed(1)}H${x.toFixed(1)}M${x.toFixed(1)} ${sy(b.c).toFixed(1)}H${(x + tw).toFixed(1)}`;
        if (b.bad) badW += bar;
        else if (up) upW += bar;
        else dnW += bar;
        if (up) upV += vol;
        else dnV += vol;
        continue;
      }
      if (b.bad) {
        (badW += wick), (badB += body);
        if (up) upV += vol;
        else dnV += vol;
      } else if (up) (upW += wick), (upB += body), (upV += vol);
      else (dnW += wick), (dnB += body), (dnV += vol);
    }
    const closeLine = chartStyle === 'line' ? line(slots.map((sl) => [sl.x, sl.b.c]), sy) : '';
    // x of a bar time on any axis (drawn trend lines keep their bar times)
    const xAtTime = (t: number): number | null => {
      if (mode === 'time') return L + ((t - d0) / (d1 - d0)) * W;
      const i = bars.findIndex((b) => b.t >= t);
      const idx = i < 0 ? bars.length - 1 : bars[i].t === t ? i : Math.max(0, i - 1);
      const first = slots[0];
      return first.x + (idx - first.i) * step;
    };

    // ---- overlays ----
    const pts = (s: Series | undefined) => slots.map((sl) => [sl.x, s?.[sl.i]] as [number, number | undefined]);
    const overlay: PaneLine[] = [];
    let cloudPaths: { up: string; dn: string } | null = null;
    // [2026-11-19] Bollinger: a faint band between upper and lower instead of two more curves, the mid line stays
    let bandPath = '';
    if (S.bb) {
      const bb = cloud(slots.map((sl) => ({ x: sl.x, a: S.bb!.upper[sl.i], b: S.bb!.lower[sl.i] })), sy);
      bandPath = bb.up + bb.dn;
      overlay.push({ cls: 'ind-bb-mid', d: line(pts(S.bb.mid), sy) });
    }
    // [2026-12-29] after the Bollinger mid line: it has the same values as MA20 and greyed its colour
    // [2026-12-12] (user) each MA line as thick as its setting (params.maWidths, default 1)
    for (const p of maKeys(S)) overlay.push({ color: MA_COLORS[p], w: P.maWidths?.[String(p)] ?? 1, d: line(pts(S.ma![p]), sy) });
    if (S.vwap) overlay.push({ cls: 'ind-vwap', d: line(pts(S.vwap), sy) });
    if (S.env) overlay.push({ cls: 'ind-env', d: line(pts(S.env.upper), sy) }, { cls: 'ind-env', d: line(pts(S.env.lower), sy) }, { cls: 'ind-env-mid', d: line(pts(S.env.mid), sy) });
    if (S.donchian) overlay.push({ cls: 'ind-donchian', d: line(pts(S.donchian.upper), sy) }, { cls: 'ind-donchian', d: line(pts(S.donchian.lower), sy) });
    // parabolic SAR: a small dot per bar (red under the price in an uptrend, blue over it in a downtrend)
    let sarUp = '';
    let sarDn = '';
    if (S.sar) {
      const r = Math.max(1.2, Math.min(2.5, step * 0.18));
      for (const sl of slots) {
        const v = S.sar.sar[sl.i];
        if (!ok(v)) continue;
        const dot = `M${(sl.x - r).toFixed(1)} ${sy(v).toFixed(1)}a${r} ${r} 0 1 0 ${(2 * r).toFixed(1)} 0a${r} ${r} 0 1 0 ${(-2 * r).toFixed(1)} 0`;
        if (S.sar.trend[sl.i] > 0) sarUp += dot;
        else sarDn += dot;
      }
    }
    // [2026-11-24] the named lines for the name tags (props.lineLabels)
    const named: { name: string; s: Series; color?: string; cls?: string }[] = [];
    for (const p of maKeys(S)) named.push({ name: `MA${p}`, s: S.ma![p], color: MA_COLORS[p] });
    if (S.bb) named.push({ name: '볼린저 중', s: S.bb.mid, color: OVERLAY_COLOR.bb });
    if (S.vwap) named.push({ name: 'VWAP', s: S.vwap, color: OVERLAY_COLOR.vwap });
    if (S.env) named.push({ name: '엔벨 상', s: S.env.upper, color: OVERLAY_COLOR.env }, { name: '엔벨 하', s: S.env.lower, color: OVERLAY_COLOR.env });
    if (S.donchian) named.push({ name: '채널 상', s: S.donchian.upper, color: OVERLAY_COLOR.donchian }, { name: '채널 하', s: S.donchian.lower, color: OVERLAY_COLOR.donchian });
    if (S.ichimoku) named.push({ name: '전환', s: S.ichimoku.tenkan, color: OVERLAY_COLOR.tenkan }, { name: '기준', s: S.ichimoku.kijun, color: OVERLAY_COLOR.kijun });
    const labelLines: LabelLine[] = named.map((n) => {
      const vis = slots.filter((sl) => ok(n.s[sl.i]));
      // [2026-11-24] the line's latest visible value next to its name
      const lastV = vis.length ? n.s[vis[vis.length - 1].i] : undefined;
      return {
        name: n.name,
        value: ok(lastV) ? (pd ? fp(lastV) : fmtInt(Math.round(lastV))) : undefined,
        color: n.color,
        pts: vis.map((sl) => [sl.x, sy(n.s[sl.i])] as [number, number]),
      };
    });
    if (cmpBase && cmpClose && props.compare) {
      const cs = slots.map((sl) => [sl.x, cmpAt(sl.i)] as [number, number]);
      overlay.push({ cls: 'ind-cmp', d: line(cs, sy) });
      const vis = slots.filter((sl) => ok(cmpAt(sl.i)));
      const lastV = vis.length ? cmpClose[vis[vis.length - 1].i] : NaN;
      const chg = ok(lastV) ? (lastV / cmpClose[cmpBase.i] - 1) * 100 : NaN;
      labelLines.push({ name: props.compare.name, value: ok(chg) ? `${chg > 0 ? '+' : ''}${chg.toFixed(2)}%` : undefined, color: '#e8c547', pts: vis.map((sl) => [sl.x, sy(cmpAt(sl.i))] as [number, number]) });
    }
    if (S.ichimoku) {
      const k = S.ichimoku;
      const cp = [...slots.map((sl) => ({ x: sl.x, a: k.senkouA[sl.i], b: k.senkouB[sl.i] })), ...futureIdx.map((f) => ({ x: f.x, a: k.senkouA[f.idx], b: k.senkouB[f.idx] }))];
      cloudPaths = cloud(cp, sy);
      // [2026-11-19] the cloud is a fill only (no span lines) and the lagging span is not drawn: both crowded the candles
      overlay.push({ cls: 'ind-tenkan', d: line(pts(k.tenkan), sy) }, { cls: 'ind-kijun', d: line(pts(k.kijun), sy) });
    }

    // ---- oscillator panes ----
    const slotOf = new Map(slots.map((sl) => [sl.i, sl]));
    const panes = osc.map((key, j) => {
      const cfg = paneOf(key, S, P, invMonths, props.invUnit, intraday);
      const top = oscTop(j);
      const ph = oscHt(j);
      let vlo = cfg.fixed ? cfg.fixed[0] : Infinity;
      let vhi = cfg.fixed ? cfg.fixed[1] : -Infinity;
      if (!cfg.fixed) {
        for (const sl of slots) for (const sr of [...cfg.series.map((x) => x.s), ...(cfg.hist ? [cfg.hist] : [])]) {
          const v = sr[sl.i];
          if (ok(v)) (vlo = Math.min(vlo, v)), (vhi = Math.max(vhi, v));
        }
        if (!(vhi > vlo)) (vlo = (ok(vlo) ? vlo : 0) - 1), (vhi = (ok(vhi) ? vhi : 0) + 1);
        if ('symmetric' in cfg && cfg.symmetric) {
          const m = Math.max(Math.abs(vlo), Math.abs(vhi));
          (vlo = -m), (vhi = m);
        }
        if ('min' in cfg && cfg.min !== undefined) vlo = Math.min(vlo, cfg.min);
        const pd = (vhi - vlo) * 0.08;
        (vlo -= pd), (vhi += pd);
      }
      const ph0 = paneHead(ph);
      const y = (v: number) => top + ph0 + ((vhi - v) / (vhi - vlo)) * (ph - ph0);
      let histUp = '';
      let histDn = '';
      if (cfg.hist) {
        for (const sl of slots) {
          const h = cfg.hist[sl.i];
          if (!ok(h)) continue;
          const y0 = y(0);
          const y1 = y(h);
          const r = `M${(sl.x - sl.w / 2).toFixed(1)} ${Math.min(y0, y1).toFixed(1)}h${sl.w.toFixed(1)}v${Math.max(0.5, Math.abs(y1 - y0)).toFixed(1)}h${(-sl.w).toFixed(1)}Z`;
          if (h >= 0) histUp += r;
          else histDn += r;
        }
      }
      const lines = cfg.series.map((sr) => ({ cls: sr.cls, d: line(pts(sr.s), y) }));
      const ticks = cfg.fixed ? cfg.guides : niceTicks(vlo, vhi, 2);
      // buy ▲ under / sell ▼ over the pane's main line at each signal bar in view
      let sigBuy = '';
      let sigSell = '';
      const on = signalLine(key, S);
      if (showSignals && on) {
        const a = Math.max(3, Math.min(5.5, step * 0.45));
        for (const g of signalsOf(key, S)) {
          const sl = slotOf.get(g.i);
          const v = on[g.i];
          if (!sl || !ok(v)) continue;
          const x = sl.x;
          if (g.side === 'buy') {
            const yb = Math.min(top + ph - 1, y(v) + 3 + a * 1.6);
            sigBuy += `M${x.toFixed(1)} ${(yb - a * 1.6).toFixed(1)}L${(x + a).toFixed(1)} ${yb.toFixed(1)}L${(x - a).toFixed(1)} ${yb.toFixed(1)}Z`;
          } else {
            const yt = Math.max(top + 1, y(v) - 3 - a * 1.6);
            sigSell += `M${x.toFixed(1)} ${(yt + a * 1.6).toFixed(1)}L${(x + a).toFixed(1)} ${yt.toFixed(1)}L${(x - a).toFixed(1)} ${yt.toFixed(1)}Z`;
          }
        }
      }
      return { key, top, h: ph, y, lines, guides: cfg.guides, ticks, label: cfg.label, histUp, histDn, series: cfg.series, sigBuy, sigSell };
    });

    // ---- x labels ----
    const labels: { x: number; text: string }[] = [];
    if (mode === 'time') {
      const sx = (t: number) => L + ((t - d0) / (d1 - d0)) * W;
      for (const t of xTicks) if (t >= d0 && t <= d1) labels.push({ x: sx(t), text: fmtKstTime(t).slice(0, 5) });
    } else {
      const gap = slots.length > 1 ? slots[1].x - slots[0].x : 70;
      const every = Math.max(1, Math.ceil(80 / gap));
      let lastKey = '';
      slots.forEach((s, j) => {
        if (j % every) return;
        if (s.x < L + 32 || s.x > L + W - 32) return; // a centered label there would be cut off
        if (intraday) {
          const day = iso(s.b.t).slice(5, 10);
          labels.push({ x: s.x, text: day !== lastKey ? `${day} ${fmtKstTime(s.b.t).slice(0, 5)}` : fmtKstTime(s.b.t).slice(0, 5) });
          lastKey = day;
        } else {
          const yr = iso(s.b.t).slice(0, 4);
          labels.push({ x: s.x, text: fmtDay(s.b.t, kind, yr !== lastKey) });
          lastKey = yr;
        }
      });
    }
    return { empty: false as const, vMax, sv, slots, sy, py, lo, hi, upW, dnW, upB, dnB, upV, dnV, badW, badB, labels, highlight, marks, overlay, cloudPaths, bandPath, panes, xOfTime, dayLines, step, closeLine, xAtTime, sarUp, sarDn, labelLines };
  }, [bars, S, indicators, kind, n, mode, props.domain, xTicks, trades, buyPrice, refPrice, date, width, intraday, L, W, priceH, volTop, volH, hs.join(), osc.join(), vp, shift, slot, barRight, chartStyle, showSignals, invMonths, showVol, props.invUnit, cmpClose, props.compare, axis]); // eslint-disable-line react-hooks/exhaustive-deps

  // ---- interaction ----
  const nearest = (mx: number): number | null => {
    if (!model || model.empty) return null;
    let best = 0;
    let bd = Infinity;
    model.slots.forEach((s, j) => {
      const d = Math.abs(s.x - mx);
      if (d < bd) (bd = d), (best = j);
    });
    return best;
  };
  const setHov = (j: number | null) => {
    setHover(j);
    if (j === null || !model || model.empty) onHover?.(null);
    else onHover?.(model.slots[j].i, model.slots[j].x < L + W / 2);
  };
  const onMove = (e: React.MouseEvent<SVGSVGElement>) => {
    if (!model || model.empty) return;
    const r = e.currentTarget.getBoundingClientRect();
    const mx = e.clientX - r.left;
    const my = e.clientY - r.top;
    if (drag.current && mode === 'index') {
      const dx = mx - drag.current.x;
      const moved = Math.round(dx / drag.current.slot);
      const end = Math.min(bars.length, Math.max(drag.current.count, drag.current.end - moved));
      setView({ end, count: drag.current.count });
      return;
    }
    if (mx < L || mx > L + W) return setHov(null);
    setHoverY(my >= TOP && my <= TOP + priceH ? my : null);
    setMarketY(marketH && my >= bottom - marketH && my <= bottom ? my - (bottom - marketH) : null);
    setHov(nearest(mx));
  };
  const onClick = (e: React.MouseEvent<SVGSVGElement>) => {
    if (tool === 'none' || !model || model.empty) return;
    const r = e.currentTarget.getBoundingClientRect();
    const mx = e.clientX - r.left;
    const my = e.clientY - r.top;
    // a drag (pan) is not a click
    if (downAt.current && Math.hypot(downAt.current.x - mx, downAt.current.y - my) > 4) return;
    if (my < TOP || my > TOP + priceH || mx < L || mx > L + W) return;
    const price = model.py(my);
    if (tool === 'hline') props.onAddHline?.(Math.round(price));
    else if (tool === 'tline') {
      const j = nearest(mx);
      if (j === null) return;
      const t = model.slots[j].b.t;
      if (!pending) setPending({ t, p: price });
      else {
        props.onAddTline?.({ t1: pending.t, p1: pending.p, t2: t, p2: price });
        setPending(null);
      }
    }
  };
  const onDown = (e: React.MouseEvent<SVGSVGElement>) => {
    const rr = e.currentTarget.getBoundingClientRect();
    downAt.current = { x: e.clientX - rr.left, y: e.clientY - rr.top };
    if (!interactive || mode !== 'index' || e.button !== 0 || !model || model.empty) return;
    const r = e.currentTarget.getBoundingClientRect();
    drag.current = { x: e.clientX - r.left, end: vp.end, count: vp.count, slot: Math.max(1, model.step) };
  };
  useEffect(() => {
    const up = () => (drag.current = null);
    window.addEventListener('mouseup', up);
    return () => window.removeEventListener('mouseup', up);
  }, []);
  // wheel zoom (non-passive listener so the page does not scroll)
  useEffect(() => {
    const el = ref.current;
    if (!el || !interactive || mode !== 'index') return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const count = Math.round(Math.min(bars.length, Math.max(MIN_BARS, vp.count * (e.deltaY > 0 ? 1.15 : 1 / 1.15))));
      // keep the bar under the cursor in place
      const r = el.getBoundingClientRect();
      const frac = Math.min(1, Math.max(0, (e.clientX - r.left - L) / (reserveTags ? barRight : W)));
      const anchor = vp.start + frac * vp.count;
      const end = Math.round(Math.min(bars.length, Math.max(count, anchor + (1 - frac) * count)));
      setView(end >= bars.length && !view ? { end: bars.length, count } : { end, count });
      // a wheel step that cannot change anything (all bars of a short symbol are shown already) does not replace the remembered zoom
      if (count !== vp.count) props.onViewCount?.(count);
    };
    el.addEventListener('wheel', onWheel, { passive: false });
    return () => el.removeEventListener('wheel', onWheel);
  }, [interactive, mode, vp, bars.length, L, W, view, reserveTags, barRight]);
  // live: a viewport that ends at the newest bar keeps following it
  // [2026-11-29] earlier bars put in front (onReachStart): the view moves by their number, so the same bars stay on screen
  const prevLen = useRef(bars.length);
  const prevFirst = useRef<number | undefined>(bars[0]?.t);
  const firstT = bars[0]?.t;
  useEffect(() => {
    const was = prevFirst.current;
    const added = was !== undefined && firstT !== undefined && firstT < was ? Math.max(0, bars.findIndex((b) => b.t === was)) : 0;
    if (view) {
      if (view.end === prevLen.current && bars.length > prevLen.current) setView({ ...view, end: bars.length });
      else if (added > 0) setView({ ...view, end: view.end + added });
    }
    // a pan in progress keeps its grip on the same bar
    if (added > 0 && drag.current) drag.current.end += added;
    prevLen.current = bars.length;
    prevFirst.current = firstT;
  }, [bars.length, firstT]); // eslint-disable-line react-hooks/exhaustive-deps
  // the oldest loaded bar is on screen after a pan / zoom of the user: ask for earlier bars, once per oldest bar
  const askedFirst = useRef<number | undefined>(undefined);
  useEffect(() => {
    if (!interactive || mode !== 'index' || !view || !props.onReachStart || firstT === undefined) return;
    if (vp.start > 0 || askedFirst.current === firstT) return;
    askedFirst.current = firstT;
    props.onReachStart();
  }, [interactive, mode, view, vp.start, firstT]); // eslint-disable-line react-hooks/exhaustive-deps

  // [2026-11-21] the handle above pane j moves the border between it and what is above (pane j - 1, or the price pane):
  // down = pane j smaller and the one above larger. Double click: pane j back to its default height
  const startSplit = (j: number) => (e: React.MouseEvent) => {
    if (e.button !== 0) return;
    e.preventDefault();
    e.stopPropagation();
    const y0 = e.clientY;
    const base = [...hs];
    const maxDown = base[j] - MIN_PANE_H;
    const maxUp = j > 0 ? base[j - 1] - MIN_PANE_H : priceH - Math.min(MIN_PRICE_H, priceH);
    let next: Record<string, number> = {};
    const move = (ev: MouseEvent) => {
      const dy = Math.max(-maxUp, Math.min(maxDown, ev.clientY - y0));
      const v = [...base];
      v[j] = base[j] - dy;
      if (j > 0) v[j - 1] = base[j - 1] + dy;
      next = Object.fromEntries(paneKeys.map((k, i) => [k, Math.round(v[i])]));
      setLiveH(next);
    };
    const up = () => {
      window.removeEventListener('mousemove', move);
      window.removeEventListener('mouseup', up);
      // every shown pane keeps the height it has now; heights of panes not shown at the moment are kept as saved
      if (Object.keys(next).length) props.onPaneHeights?.({ ...(props.paneHeights || {}), ...next });
      setLiveH(null);
    };
    window.addEventListener('mousemove', move);
    window.addEventListener('mouseup', up);
  };
  const resetPane = (key: string) => {
    const m = { ...(props.paneHeights || {}) };
    delete m[key];
    props.onPaneHeights?.(m);
  };

  const h = model && !model.empty && hover !== null ? model.slots[hover] : null;
  const last = model && !model.empty ? model.slots[model.slots.length - 1] : null;
  const axisX = axis === 'left' ? L - 6 : L + W + 6;
  const anchorAxis = axis === 'left' ? 'end' : 'start';
  // [2026-11-19] legends always at the top left of their pane (they used to jump to the right edge with the cursor)
  const legendX = L + 4;
  const legendAnchor = 'start';
  const li = h ? h.i : last ? last.i : -1;
  const showLegend = axis === 'right';
  // [2026-11-19] the hovered (else the last) bar: when + OHLC + change vs the previous close, first line of the price legend
  const infoSlot = h || last;
  // [2026-11-30] a bar of the newest day: the same reference as the last-price tag (refPrice)
  const infoRef = infoSlot
    ? intraday && Math.floor((infoSlot.b.t + KST) / 86400000) === lastDayN && refPrice !== undefined
      ? refPrice
      : refCloseAt(bars, infoSlot.i, intraday)
    : undefined;
  // [2026-11-29] reference of the drawn lines' change: the same one the last-price tag uses (intraday: the previous trading day's
  // close; D / W / M / Y: the bar before the last one)
  const drawRef = intraday ? refPrice : bars.length ? refCloseAt(bars, bars.length - 1, false) : undefined;
  // [2026-11-29] the days on screen of a tick / minute chart, each with the close of the day before it (the newest day: refPrice,
  // which also knows the warm-up bars and the quote's previous close; an older day: the last loaded bar before it)
  const daySegs = useMemo(() => {
    const out: { day: number; x0: number; x1: number; ref?: number }[] = [];
    if (!intraday || !model || model.empty) return out;
    for (const sl of model.slots) {
      const day = Math.floor((sl.b.t + KST) / 86400000);
      const last = out[out.length - 1];
      if (last && last.day === day) last.x1 = sl.x + sl.w / 2;
      else out.push({ day, x0: Math.max(L, sl.x - sl.w / 2), x1: sl.x + sl.w / 2, ref: refCloseAt(bars, sl.i, true) });
    }
    if (out.length) {
      const newest = out[out.length - 1];
      const lastDay = Math.floor((bars[bars.length - 1].t + KST) / 86400000);
      if (newest.day === lastDay) newest.ref = refPrice ?? newest.ref;
      if (out[0].ref === undefined && out.length > 1 && warm.length) out[0].ref = warm[warm.length - 1].c;
    }
    return out;
  }, [model, bars, intraday, refPrice, warm, L]);
  /** bars between two bar times (null: one of them is not among the loaded bars) */
  const barsBetween = (ta: number, tb: number): number | null => {
    const ia = bars.findIndex((b) => b.t === ta);
    const ib = bars.findIndex((b) => b.t === tb);
    return ia < 0 || ib < 0 ? null : Math.abs(ib - ia);
  };

  // [2026-12-18] the bar / indicator summary sits in the header strip above the plot - nothing inside the plot to keep off
  const refLabelAt = (x0: number, _y: number) => ({ x: x0 + 4, anchor: 'start' as const });
  // [2026-11-30] 상한가 / 하한가 runs (index of bars), recomputed with the bars only
  const limitRunsAll = useMemo(() => {
    if (!props.priceLimits || !bars.length || (kind !== 'min' && kind !== 'tick' && kind !== 'day')) return [];
    const rule: LimitRule = props.priceLimits === true ? 'stock' : props.priceLimits;
    // [2026-12-23] the limits are set from the official previous close (r of a KIS day bar) when the bar has it
    if (kind === 'day') return limitRuns(bars.map((b) => b.c), (i) => bars[i].r || (i > 0 ? bars[i - 1].c : null), rule);
    const cutoff = (rule === 'futures' ? 15 * 60 + 45 : 15 * 60 + 30) * 60000;
    // minute / tick: each day's base = the previous day's KRX close (last bar starting by 15:30); today's = refClose when given
    const dayOf = (t: number) => kstDayNo(t);
    const krxClose = new Map<number, number>();
    for (const b of bars) {
      const hm = (b.t + 9 * 3600000) % 86400000;
      if (hm <= cutoff) krxClose.set(dayOf(b.t), b.c);
    }
    const days = [...new Set(bars.map((b) => dayOf(b.t)))].sort((a, b) => a - b);
    const baseByDay = new Map<number, number>();
    days.forEach((d, k) => {
      const prev = k > 0 ? krxClose.get(days[k - 1]) : undefined;
      if (prev) baseByDay.set(d, prev);
    });
    const today = kstDayNo(Date.now());
    if (props.refClose && props.refClose > 0 && days.includes(today)) baseByDay.set(today, props.refClose);
    return limitRuns(bars.map((b) => b.c), (i) => baseByDay.get(dayOf(bars[i].t)) ?? null, rule);
  }, [props.priceLimits, bars, kind, props.refClose]);
  const limitBands = useMemo(() => {
    if (!limitRunsAll.length || !model || model.empty) return [];
    const at = new Map(model.slots.map((s) => [s.i, s]));
    const out: { x: number; w: number; up: boolean; label: string }[] = [];
    for (const r of limitRunsAll) {
      let a: (typeof model.slots)[number] | undefined;
      let b: (typeof model.slots)[number] | undefined;
      for (let i = r.from; i <= r.to; i++) {
        const s = at.get(i);
        if (s) (a = a ?? s), (b = s);
      }
      if (!a || !b) continue;
      const half = Math.max(1, model.step / 2);
      const rule: LimitRule = props.priceLimits === true || !props.priceLimits ? 'stock' : props.priceLimits;
      out.push({ x: a.x - half, w: b.x - a.x + 2 * half, up: r.up, label: `${LIMIT_LABEL[rule][r.up ? 0 : 1]} ${pd ? fp(r.price) : fmtInt(r.price)}` });
    }
    return out;
  }, [limitRunsAll, model, props.priceLimits]); // eslint-disable-line react-hooks/exhaustive-deps
  const profile = useVolumeProfile(indicators.includes('vprofile') && model && !model.empty ? model.slots : null, priceH); // [2026-12-29] 매물대
  const tagCache = useRef<{ key: string; placed: PlacedLabel[] } | null>(null);
  const lineTags = useMemo(() => {
    if (!props.lineLabels || !model || model.empty || !model.labelLines.length) return [];
    const sl = model.slots;
    // [2026-12-14] (user 2026-12-14) an empty strip right of the newest bar (the cloud's slots): the tags in one column there, highest
    // value on top, not overlapping (cheap - laid out again with every value)
    const right = stackLabelsRight(model.labelLines, sl[sl.length - 1].x + model.step / 2 + 6, { x: L, y: TOP, w: W, h: priceH });
    if (right) return right;
    // [2026-11-30] same layout -> same places, fresh values (placing costs tens of ms on a long chart and ran for every trade)
    const key = [sl.length, sl[0].i, sl[sl.length - 1].i, model.step, L, W, TOP, priceH, model.lo.toPrecision(6), model.hi.toPrecision(6), model.labelLines.map((l) => l.name).join(',')].join('|');
    const hit = tagCache.current;
    if (hit && hit.key === key) {
      const cur = new Map(model.labelLines.map((l) => [l.name, l]));
      return hit.placed.map((p) => {
        const v = cur.get(p.name)?.value;
        return v === p.value ? p : { ...p, value: v, w: tagWidth(p.name, v) };
      });
    }
    const candles: Box[] = model.slots.map((sl) => {
      const top = model.sy(sl.b.h);
      return { x: sl.x - Math.max(1.5, sl.w / 2), y: top, w: Math.max(3, sl.w), h: Math.max(2, model.sy(sl.b.l) - top) };
    });
    const blocked: Box[] = [];
    const placed = placeLineLabels(model.labelLines, candles, blocked, { x: L, y: TOP, w: W, h: priceH });
    tagCache.current = { key, placed };
    return placed;
  }, [props.lineLabels, model, L, W, priceH]); // eslint-disable-line react-hooks/exhaustive-deps
  // [2026-12-29] the 전일 종가 / 보유 평단 lines stop at the tag column: they ran through the tags' text
  const lineEnd = lineTags.length && lineTags[0].valW !== undefined ? lineTags[0].x - 4 : L + W;
  // [2026-11-28] what the alert note box keeps off: the candles, the overlay lines, the legend block
  const noteAvoid = useMemo(() => {
    const out = { candles: [] as Box[], lines: [] as [number, number][][], blocked: [] as Box[] };
    if (!props.alerts?.length || !model || model.empty) return out;
    out.candles = model.slots.map((sl) => {
      const top = model.sy(sl.b.h);
      return { x: sl.x - Math.max(1.5, sl.w / 2), y: top, w: Math.max(3, sl.w), h: Math.max(2, model.sy(sl.b.l) - top) };
    });
    out.lines = model.labelLines.map((ln) => ln.pts);
    // the envelope's centre line is drawn without a name tag - it is a chart line all the same
    const mid = S.env?.mid;
    if (mid) out.lines.push(model.slots.filter((sl) => Number.isFinite(mid[sl.i])).map((sl) => [sl.x, model.sy(mid[sl.i])] as [number, number]));
    return out;
  }, [props.alerts, model, S, L, W]); // eslint-disable-line react-hooks/exhaustive-deps
  // the place found for each note box, kept until the chart (noteAvoid) or the box changes - a crosshair move renders the chart
  // again and the search costs tens of ms on a full chart (Codex review 2026-11-28)
  const notePos = useRef(new Map<string | number, { av: unknown; sig: string; x: number; y: number }>());

  return (
    <div className={`price-chart ${interactive ? 'interactive' : ''}`} ref={ref} style={{ height }}>
      {model && !model.empty && width > 0 && (
        <svg width={width} height={height} onMouseMove={onMove} onMouseDown={onDown} onClick={onClick} className={tool !== 'none' ? 'drawing' : undefined} onMouseLeave={() => (setHov(null), setHoverY(null), setMarketY(null))} onDoubleClick={() => interactive && (setView(null), props.onViewCount?.(0))}>
          {props.market && <ChartContext {...props.market} slots={model.slots} cursor={h?.b.t} cursorI={h ? model.slots.indexOf(h) : undefined} mouseY={h ? marketY ?? undefined : undefined}
            left={L} width={W} top={bottom-marketH} height={marketH}/>}
          <defs>
            <clipPath id={clipId}>
              <rect x={L} y={0} width={W} height={height} />
            </clipPath>
          </defs>
          {/* price grid + axis */}
          {niceTicks(model.lo, model.hi).map((p) => (
            <g key={p}>
              <line x1={L} x2={L + W} y1={model.sy(p)} y2={model.sy(p)} className="pc-grid" />
              <text x={axisX} y={model.sy(p) + 3.5} className="pc-axis" textAnchor={anchorAxis}>
                {Number.isInteger(p) ? fmtInt(p) : fp(p)}
              </text>
            </g>
          ))}
          {showVol && showLegend && model.vMax > 0 && volH > 40 && (
            <text x={axisX} y={model.sv(model.vMax) + 9} className="pc-axis" textAnchor={anchorAxis}>
              {fmtNum(model.vMax, 0)}
            </text>
          )}
          {!showLegend && showVol && (
            <text x={axisX} y={volTop + 10} className="pc-axis" textAnchor={anchorAxis}>
              거래량
            </text>
          )}
          {model.labels.map((l, i) => (
            <g key={i}>
              <line x1={l.x} x2={l.x} y1={TOP} y2={bottom} className="pc-grid" />
              <text x={l.x} y={height - 6} className="pc-axis" textAnchor="middle">
                {l.text}
              </text>
            </g>
          ))}
          {model.dayLines.map((x, i) => (
            <line key={i} x1={x} x2={x} y1={TOP} y2={bottom} className="pc-dayline" />
          ))}
          {model.highlight && <rect x={model.highlight.x} y={TOP} width={model.highlight.w} height={bottom - TOP} className="pc-today" />}

          <g clipPath={`url(#${clipId})`}>
            {/* [2026-11-30] 상한가 / 하한가 runs: a band behind everything in the price pane */}
            {limitBands.map((lb, k) => (
              <g key={`lim${k}`} className={`pc-limit ${lb.up ? 'up' : 'down'}`} pointerEvents="none">
                <rect x={lb.x} y={TOP} width={lb.w} height={priceH} />
                {lb.w > 46 && (
                  <text x={lb.x + 3} y={TOP + priceH - 4}>
                    {lb.label}
                  </text>
                )}
              </g>
            ))}
            {/* [2026-11-19] back to front: context fills, reference lines, then the candles on top */}
            {/* [2026-12-29] 매물대 */}
            {profile && <VolumeProfile part="bars" vp={profile} sy={model.sy} x={L} width={barRight} last={bars[bars.length - 1]?.c} />}
            {model.bandPath && <path d={model.bandPath} className="ind-bb-band" />}
            {model.cloudPaths && (
              <>
                <path d={model.cloudPaths.up} className="ind-cloud-up" />
                <path d={model.cloudPaths.dn} className="ind-cloud-dn" />
              </>
            )}
            {model.overlay.map((o, i) => (
              <path key={i} d={o.d} className={`ind-line ${o.cls || ''}`} style={o.color || o.w ? { stroke: o.color, strokeWidth: o.w && o.w !== 1 ? 1.2 * o.w : undefined } : undefined} />
            ))}
            {lineTags.map((t) => (
              <g key={t.name} className="pc-line-tag" pointerEvents="none">
                <rect x={t.x} y={t.y} width={t.w} height={t.h} rx={3} style={{ stroke: t.color }} />
                {t.valW !== undefined ? (
                  // [2026-12-18] column: value right-aligned on the widest value, then the name
                  <>
                    {t.value && (
                      <text x={t.x + 4 + t.valW} y={t.y + t.h - 3.5} textAnchor="end" className="pc-line-tag-val" style={{ fill: t.color }}>
                        {t.value}
                      </text>
                    )}
                    <text x={t.x + 4 + t.valW + (t.valW ? 5 : 0)} y={t.y + t.h - 3.5} style={{ fill: t.color }}>
                      {t.name}
                    </text>
                  </>
                ) : (
                  <text x={t.x + t.w / 2} y={t.y + t.h - 3.5} textAnchor="middle" style={{ fill: t.color }}>
                    {t.name}
                    {t.value && <tspan className="pc-line-tag-val"> {t.value}</tspan>}
                  </text>
                )}
              </g>
            ))}
            {chartStyle === 'line' ? (
              <path d={model.closeLine} className="pc-close-line" />
            ) : (
              <>
                <path d={model.upW} className={`pc-up-line ${chartStyle === 'ohlc' ? 'ohlc' : ''}`} />
                <path d={model.dnW} className={`pc-dn-line ${chartStyle === 'ohlc' ? 'ohlc' : ''}`} />
                <path d={model.upB} className="pc-up" />
                <path d={model.dnB} className="pc-dn" />
                {model.badW && <path d={model.badW} className={`pc-bad-line ${chartStyle === 'ohlc' ? 'ohlc' : ''}`} />}
                {model.badB && <path d={model.badB} className="pc-bad" />}
              </>
            )}
            {profile && <VolumeProfile part="text" vp={profile} sy={model.sy} x={L} width={barRight} />}
            {showVol && <rect x={L} y={volTop} width={W} height={volH} className="pc-pane" />}
            <path d={model.upV} className="pc-up vol" />
            <path d={model.dnV} className="pc-dn vol" />
            {model.panes.map((p) => (
              <g key={p.key}>
                <rect x={L} y={p.top} width={W} height={p.h} className="pc-pane" />
                {p.guides.map((g) => (
                  <line key={g} x1={L} x2={L + W} y1={p.y(g)} y2={p.y(g)} className="pc-guide" />
                ))}
                <path d={p.histUp} className="pc-up vol" />
                <path d={p.histDn} className="pc-dn vol" />
                {p.lines.map((l, i) => (
                  <path key={i} d={l.d} className={`ind-line ${l.cls}`} />
                ))}
                {p.sigBuy && <path d={p.sigBuy} className="pc-sig-buy" />}
                {p.sigSell && <path d={p.sigSell} className="pc-sig-sell" />}
                {p.key === 'investor' && props.invNote && !p.lines.some((l) => l.d) && (
                  <text x={L + W / 2} y={p.top + p.h / 2 + 4} className="pc-axis" textAnchor="middle">
                    {props.invNote}
                  </text>
                )}
                {props.paneNotes?.[p.key] && !p.lines.some((l) => l.d) && !p.histUp && (
                  <text x={L + W / 2} y={p.top + p.h / 2 + 4} className="pc-axis" textAnchor="middle">
                    {props.paneNotes[p.key]}
                  </text>
                )}
                {RECORD_PANES.includes(p.key) && props.mktNote && !p.lines.some((l) => l.d) && (
                  <text x={L + W / 2} y={p.top + p.h / 2 + 4} className="pc-axis" textAnchor="middle">
                    {props.mktNote}
                  </text>
                )}
                {p.key === 'investor' && intraday && props.mktNote && !p.lines.some((l) => l.d) && (
                  <text x={L + W / 2} y={p.top + p.h / 2 + 4} className="pc-axis" textAnchor="middle">
                    {props.mktNote}
                  </text>
                )}
                {p.key === 'program' && props.pgmNote && !p.lines.some((l) => l.d) && (
                  <text x={L + W / 2} y={p.top + p.h / 2 + 4} className="pc-axis" textAnchor="middle">
                    {props.pgmNote}
                  </text>
                )}
              </g>
            ))}
            {model.sarUp && <path d={model.sarUp} className="ind-sar-up" />}
            {model.sarDn && <path d={model.sarDn} className="ind-sar-dn" />}
          </g>
          {model.panes.map((p) => (
            <g key={p.key}>
              {!showLegend && (
                <text x={axisX} y={p.top + 11} className="pc-axis pc-pane-label" textAnchor={anchorAxis}>
                  {p.label}
                </text>
              )}
              {p.ticks.map((g) => (
                <text key={g} x={axisX} y={p.y(g) + 3.5} className="pc-axis" textAnchor={anchorAxis}>
                  {fmtNum(g, Math.abs(g) < 10 ? 1 : 0)}
                </text>
              ))}
              {showLegend && (
                <text x={legendX} y={p.top + 12} className="pc-legend pc-legend-halo" textAnchor={legendAnchor}>
                  <tspan className="pc-legend-name">{p.label}</tspan>
                  {p.series.map((s) => (
                    <tspan key={s.name} className={`lg-${s.cls}`} dx={8}>
                      {s.name} <tspan className="pc-legend-val">{fmtNum(s.s[li], key2digits(p.key))}</tspan>
                    </tspan>
                  ))}
                </text>
              )}
            </g>
          ))}
          {showLegend && showVol && <VolLegend x={legendX} y={volTop + 11} vol={li >= 0 ? bars[li]?.v : undefined} />}
          {/* [2026-12-18] summary strip above the price pane, top left (user): line 1 the bar, line 2 the price-pane indicators */}
          {showLegend && infoSlot && (
            <g pointerEvents="none">
              <text x={legendX} y={TOP0 + 2} className="pc-legend pc-legend-halo">
                <tspan className="pc-legend-name">{barWhen(infoSlot.b, kind)}</tspan>
                {([['시', infoSlot.b.o], ['고', infoSlot.b.h], ['저', infoSlot.b.l], ['종', infoSlot.b.c]] as [string, number][]).map(([name, v], k) => (
                  <tspan key={name} dx={k ? 7 : 9}>
                    {name} <tspan className={`pc-legend-val ${tone(v, infoRef)}`}>{fp(v)}</tspan>
                    {W >= 540 && infoRef ? <tspan className={`pc-legend-pct ${tone(v, infoRef)}`} dx={3}>{signedPct(v, infoRef)}</tspan> : null}
                  </tspan>
                ))}
                <tspan dx={9}>거래량 <tspan className="pc-legend-val">{fmtInt(infoSlot.b.v)}</tspan></tspan>
                {W >= 640 && infoRef ? <tspan dx={9} className="pc-legend-pct">{intraday || kind === 'day' ? '(전일 종가 대비)' : '(직전 봉 종가 대비)'}</tspan> : null}
              </text>
              <text x={legendX} y={TOP0 + 16} className="pc-legend pc-legend-halo">
                {summaryRow(S, P, li, W < 900).map((l, k) => (
                  <tspan key={k} dx={k ? (l.group ? 14 : 7) : 0}>
                    {l.color && <tspan style={{ fill: l.color }}>■ </tspan>}
                    {l.label} <tspan className="pc-legend-val">{fmtNum(l.value, l.digits ?? 1)}</tspan>
                  </tspan>
                ))}
                {profile && W >= 420 && (
                  <tspan dx={14}>
                    <tspan className="pc-vp-key">■ </tspan>
                    {profileAt(profile, hoverY === null ? null : model.py(hoverY), fp).name}{' '}
                    <tspan className="pc-legend-val">{profileAt(profile, hoverY === null ? null : model.py(hoverY), fp).text}</tspan>
                  </tspan>
                )}
              </text>
            </g>
          )}

          {/* user drawings: horizontal lines (price) and trend lines (bar time + price) */}
          <g clipPath={`url(#${clipId})`}>
            {/* [2026-11-29] the line's price with its change against the previous close, like the last-price tag (user) */}
            {(props.hlines || []).filter((p) => p > model.lo && p < model.hi).map((p, i) => (
              <g key={`h${i}`}>
                <line x1={L} x2={L + W} y1={model.sy(p)} y2={model.sy(p)} className="pc-hline" />
                <text x={L + 4} y={model.sy(p) - 3} className="pc-label">
                  {fp(p)}
                  {drawRef ? <tspan className={`pc-hline-pct ${p > drawRef ? 'up' : p < drawRef ? 'dn' : ''}`}>{` (${signedPct(p, drawRef)})`}</tspan> : null}
                </text>
              </g>
            ))}
            {/* [2026-11-29] a trend line says its slope at its middle (user): total change / bars / change per bar */}
            {(props.tlines || []).map((l, i) => {
              const x1 = model.xAtTime(l.t1);
              const x2 = model.xAtTime(l.t2);
              if (x1 === null || x2 === null) return null;
              const y1 = model.sy(l.p1);
              const y2 = model.sy(l.p2);
              const txt = [angleText(x1, y1, x2, y2), slopeText(l, barsBetween(l.t1, l.t2))].filter(Boolean).join(' · ');
              const up = (l.t1 <= l.t2 ? l.p2 - l.p1 : l.p1 - l.p2) >= 0;
              return (
                <g key={`t${i}`}>
                  <line x1={x1} x2={x2} y1={y1} y2={y2} className="pc-tline" />
                  {txt ? (
                    <text x={(x1 + x2) / 2} y={(y1 + y2) / 2 - 6} textAnchor="middle" className={`pc-label pc-slope ${up ? 'up' : 'dn'}`}>
                      {txt}
                    </text>
                  ) : null}
                </g>
              );
            })}
            {pending && hoverY !== null && h && (() => {
              const px = model.xAtTime(pending.t) ?? 0;
              const py = model.sy(pending.p);
              const cur = { t1: pending.t, p1: pending.p, t2: h.b.t, p2: model.py(hoverY) };
              const txt = [angleText(px, py, h.x, hoverY), slopeText(cur, barsBetween(cur.t1, cur.t2))].filter(Boolean).join(' · ');
              return (
                <g>
                  <line x1={px} x2={h.x} y1={py} y2={hoverY} className="pc-tline pending" />
                  {txt ? (
                    <text x={(px + h.x) / 2} y={(py + hoverY) / 2 - 6} textAnchor="middle" className="pc-label pc-slope">
                      {txt}
                    </text>
                  ) : null}
                </g>
              );
            })()}
          </g>

          {/* [2026-11-23] rebound alert bells */}
          {(props.alerts || []).map((a) => {
            const x = model.xAtTime(a.t);
            if (x === null || x < L || x > L + W) return null;
            let bar: Bar | undefined;
            for (let k = bars.length - 1; k >= 0; k--) {
              if (bars[k].t <= a.t) {
                bar = bars[k];
                break;
              }
            }
            const y = Math.max(16, (bar ? model.sy(bar.h) : model.sy(model.hi)) - 8);
            // [2026-11-28] the alert's reasons in a box near the bell (user);
            // it takes no mouse events (the chart under it stays usable)
            const wide = (s: string) => [...s].reduce((n, ch) => n + (ch.charCodeAt(0) > 255 ? 11.5 : 6.4), 0);
            // [2026-12-05] lines wrapped to about 42 % of the pane (user: the box ran across the whole chart)
            const maxW = Math.min(W - 8, Math.max(240, Math.round(W * 0.42)));
            const note = wrapLines((a.note || []).filter(Boolean), maxW - 14, wide);
            const lineH = 14;
            const bw = Math.min(W - 8, Math.max(0, ...note.map(wide)) + 14);
            const bh = note.length * lineH + 8;
            // [2026-11-28] in the empty part of the pane above or below the bell, off the candles and the lines (user)
            let pos = { x, y };
            if (note.length) {
              const sig = [x, y, bw, bh, L, TOP, W, priceH].join();
              const hit = notePos.current.get(a.id);
              if (hit && hit.av === noteAvoid && hit.sig === sig) pos = hit;
              else {
                pos = placeNoteBox({ x, y }, bw, bh, noteAvoid.candles, noteAvoid.lines, noteAvoid.blocked, { x: L, y: TOP, w: W, h: priceH });
                notePos.current.set(a.id, { av: noteAvoid, sig, ...pos });
              }
            }
            const { x: bx, y: by } = pos;
            return (
              <g key={a.id}>
                {note.length > 0 && (
                  <g className="pc-bell-note" pointerEvents="none">
                    <rect x={bx} y={by} width={bw} height={bh} rx={4} />
                    {note.map((ln, k) => (
                      <text key={k} x={bx + 7} y={by + 15 + k * lineH} className={k === 0 ? 'head' : ''}>
                        {ln}
                      </text>
                    ))}
                  </g>
                )}
                <text x={x} y={y} textAnchor="middle" className="pc-bell" onMouseDown={(e) => e.stopPropagation()} onClick={(e) => (e.stopPropagation(), props.onAlertClick?.(a.id))}>
                  🔔<title>{a.title}</title>
                </text>
              </g>
            );
          })}

          {/* position + fills */}
          {/* [2026-11-29] several days on screen (user): each day has its own previous close, drawn over that day only. One day: the
              line across the pane as before */}
          {daySegs.length > 1
            ? daySegs.map((g, k) =>
                g.ref && g.ref > model.lo && g.ref < model.hi ? (
                  <g key={`ref${g.day}`}>
                    <line x1={g.x0} x2={k === daySegs.length - 1 ? lineEnd : Math.min(g.x1, lineEnd)} y1={model.sy(g.ref)} y2={model.sy(g.ref)} className="pc-ref" />
                    {(k === daySegs.length - 1 ? L + W : g.x1) - g.x0 > 96 ? (
                      (() => {
                        const at = k === daySegs.length - 1 ? refLabelAt(g.x0, model.sy(g.ref) - 3) : { x: g.x0 + 4, anchor: 'start' as const };
                        return (
                          <text x={at.x} y={model.sy(g.ref) - 3} className="pc-label pc-ref-label pc-legend-halo" textAnchor={at.anchor}>
                            전일 종가 {fp(g.ref)}
                          </text>
                        );
                      })()
                    ) : (
                      <title>전일 종가 {fp(g.ref)}</title>
                    )}
                  </g>
                ) : null,
              )
            : refPrice && refPrice > model.lo && refPrice < model.hi && (
                <g>
                  <line x1={L} x2={lineEnd} y1={model.sy(refPrice)} y2={model.sy(refPrice)} className="pc-ref" />
                  {(() => {
                    const at = refLabelAt(L, model.sy(refPrice) - 3);
                    return (
                      <text x={at.x} y={model.sy(refPrice) - 3} className="pc-label pc-ref-label pc-legend-halo" textAnchor={at.anchor}>
                        전일 종가 {fp(refPrice)}
                      </text>
                    );
                  })()}
                </g>
              )}
          {buyPrice && buyPrice > model.lo && buyPrice < model.hi && (() => {
            const y0 = model.sy(buyPrice);
            const col = lineTags.length && lineTags[0].valW !== undefined ? lineTags : null;
            if (!col) {
              return (
                <g>
                  <line x1={L} x2={L + W} y1={y0} y2={y0} className="pc-pos" />
                  <text x={L + W - 4} y={y0 - 4} className="pc-label" textAnchor="end">
                    보유 평단 {fmtInt(buyPrice)}
                  </text>
                </g>
              );
            }
            // [2026-12-18] (user) the tag column keeps the MA values in order: 보유 평단 stands above or below it, a leader to its line
            const th = col[0].h;
            const cTop = Math.min(...col.map((t) => t.y));
            const cBot = Math.max(...col.map((t) => t.y + t.h));
            const val = fmtInt(buyPrice);
            const vw = Math.ceil(textW(val));
            const tw = Math.ceil(4 + vw + 5 + textW('보유 평단') + 5);
            const x = col[0].x;
            let ty = y0 - th / 2;
            let lead = false;
            if (ty + th > cTop - 2 && ty < cBot + 2) {
              lead = true;
              const above = cTop - 8 - th;
              const below = cBot + 8;
              const roomA = above >= TOP;
              const roomB = below + th <= TOP + priceH;
              ty = roomA && (!roomB || y0 - cTop <= cBot - y0) ? above : roomB ? below : Math.max(TOP, above);
            }
            const lx = x - 4;
            return (
              <g>
                <line x1={L} x2={lineEnd} y1={y0} y2={y0} className="pc-pos" />
                <g className="pc-line-tag pc-pos-tag" pointerEvents="none">
                  {lead && <polyline points={`${x},${ty + th / 2} ${lx},${ty + th / 2} ${lx},${y0}`} className="pc-pos-lead" />}
                  {lead && <circle cx={lx} cy={y0} r={2} className="pc-pos-dot" />}
                  <rect x={x} y={ty} width={tw} height={th} rx={3} />
                  <text x={x + 4 + vw} y={ty + th - 3.5} textAnchor="end" className="pc-line-tag-val">
                    {val}
                  </text>
                  <text x={x + 4 + vw + 5} y={ty + th - 3.5}>
                    보유 평단
                  </text>
                </g>
              </g>
            );
          })()}
          {model.marks.map((t, i) => {
            if (intraday) {
              const x = model.xOfTime(t.ts);
              if (x === null) return null;
              return (
                <g key={i}>
                  <line x1={x} x2={x} y1={TOP} y2={bottom} className={t.side === 'BUY' ? 'pc-buy' : 'pc-sell'} />
                  <circle cx={x} cy={model.sy(t.price)} r={4} className={t.side === 'BUY' ? 'pc-buy-dot' : 'pc-sell-dot'} />
                </g>
              );
            }
            return (
              <g key={i}>
                <line x1={L} x2={L + W} y1={model.sy(t.price)} y2={model.sy(t.price)} className={t.side === 'BUY' ? 'pc-buy' : 'pc-sell'} />
                <text x={L + 4} y={model.sy(t.price) - 3} className="pc-label">
                  {t.side === 'BUY' ? '매수' : '매도'} {fmtInt(t.price)} ({fmtKstTime(t.ts).slice(0, 5)})
                </text>
              </g>
            );
          })}

          {/* last price tag (right axis) */}
          {/* [2026-11-24] two lines: price and the change against the previous close (intraday: previous trading day's close,
              D/W/M/Y: previous bar); red up / blue down / black flat */}
          {axis === 'right' && last && (() => {
            const ref = intraday ? refPrice : refCloseAt(bars, last.i, false);
            const c = last.b.c;
            const cls = ref === undefined ? (c >= last.b.o ? 'up' : 'dn') : c > ref ? 'up' : c < ref ? 'dn' : 'flat';
            return <PriceTag x={L + W + 2} y={model.sy(c)} text={fp(c)} sub={ref ? signedPct(c, ref) : undefined} cls={cls} />;
          })()}

          {/* hover */}
          {h && props.crosshair !== false && (
            <g pointerEvents="none">
              <line x1={h.x} x2={h.x} y1={TOP} y2={bottom} className="pc-cross" />
              {hoverY !== null ? (
                <>
                  <line x1={L} x2={L + W} y1={hoverY} y2={hoverY} className="pc-cross" />
                  {axis === 'right' && <PriceTag x={L + W + 2} y={hoverY} text={fp(model.py(hoverY))} cls="cross" />}
                </>
              ) : (
                <line x1={L} x2={L + W} y1={model.sy(h.b.c)} y2={model.sy(h.b.c)} className="pc-cross" />
              )}
            </g>
          )}
        </svg>
      )}
      {/* [2026-11-21] values of the hovered bar beside the vertical line, one box per pane, on the side with more room */}
      {showLegend && h && model && !model.empty && (() => {
        const rightSide = h.x < L + W / 2;
        const pos = rightSide ? { left: h.x + 8 } : { right: width - h.x + 8 };
        // the names stay at the top left of each pane: a box that would cover them starts below them
        const near = (labelW: number, boxW: number) => (rightSide ? h.x + 8 < L + labelW : h.x - 8 - boxW < L + labelW);
        const rows = legendRows(S, P, h.i, true);
        // [2026-12-05] the price box sits next to the hovered bar (user): above its high, else below its low, and a solid leader
        // line joins every box to the point it describes
        const ROW = FLY_ROW;
        const boxH = rows.length * ROW + 4;
        const minTop = TOP + 4;
        const hiY = model.sy(h.b.h);
        const loY = model.sy(h.b.l);
        let priceTop = hiY - boxH - 28;
        if (priceTop < minTop) priceTop = loY + 28 + boxH <= TOP + priceH ? loY + 28 : minTop;
        const cornerX = rightSide ? h.x + 8 : h.x - 8;
        const leads: { x1: number; y1: number; x2: number; y2: number }[] = [];
        if (rows.length) {
          const above = priceTop + boxH <= hiY;
          leads.push({ x1: cornerX, y1: above ? priceTop + boxH : priceTop, x2: h.x, y2: model.sy(h.b.c) });
        }
        for (const p of model.panes) {
          const s0 = p.series[0];
          const v = s0?.s[h.i];
          if (!s0 || v === undefined || !Number.isFinite(v)) continue;
          const top = p.top + (near(230, 130) ? 15 : 1);
          const n = p.series.length + (p.key === 'macd' ? 1 : 0);
          const y2 = p.y(v);
          const y1 = Math.min(top + n * ROW + 2, Math.max(top, y2));
          if (Math.abs(y2 - y1) > 3) leads.push({ x1: cornerX, y1, x2: h.x, y2 });
        }
        return (
          <>
            {leads.length > 0 && (
              <svg className="pc-lead-layer" width={width} height={height}>
                {leads.map((l, k) => (
                  <g key={k}>
                    <line x1={l.x1} y1={l.y1} x2={l.x2} y2={l.y2} className="pc-lead" />
                    <circle cx={l.x2} cy={l.y2} r={2.5} className="pc-lead-dot" />
                  </g>
                ))}
              </svg>
            )}
            {rows.length > 0 && (
              <div className="pc-fly" style={{ ...pos, top: priceTop }}>
                {rows.map((row, j) => (
                  <div key={j}>
                    {row.map((l, k) => (
                      <span key={k}>
                        {l.color && <i style={{ background: l.color }} />}
                        {l.label} <b>{fmtNum(l.value, l.digits ?? 1)}</b>
                      </span>
                    ))}
                  </div>
                ))}
              </div>
            )}
            {showVol && volH > 26 && (
              <div className="pc-fly" style={{ ...pos, top: volTop + (near(50, 120) ? 14 : 1) }}>
                <span>
                  거래량 <b>{fmtInt(h.b.v)}</b>
                </span>
              </div>
            )}
            {model.panes.map((p) => {
              const hist = p.key === 'macd' ? S.macd?.hist[h.i] : undefined;
              if (!p.series.length) return null;
              return (
                <div key={p.key} className="pc-fly" style={{ ...pos, top: p.top + (near(230, 130) ? 15 : 1) }}>
                  {p.series.map((s) => (
                    <div key={s.name} className={`lg-${s.cls}`}>
                      {s.name} <b>{fmtNum(s.s[h.i], key2digits(p.key))}</b>
                    </div>
                  ))}
                  {p.key === 'macd' && (
                    <div>
                      오실레이터 <b>{fmtNum(hist, 2)}</b>
                    </div>
                  )}
                </div>
              );
            })}
          </>
        );
      })()}
      {model &&
        !model.empty &&
        width > 0 &&
        paneKeys.map((k, j) => (
          <span key={k}>
            {props.onPaneHeights && (
              <div className="pc-split" style={{ top: paneTop(j) - GAP / 2 - 4, left: L, width: W }} onMouseDown={startSplit(j)} onDoubleClick={() => resetPane(k)} title="끌어서 위 칸과 이 칸의 높이 조절 · 더블클릭: 이 칸 기본 높이" />
            )}
            {props.onRemovePane && (
              <button type="button" className="pc-pane-x" style={{ top: paneTop(j) + 2, left: L + W - 17 }} onClick={() => props.onRemovePane?.(k)} title="이 칸 닫기 (지표 메뉴에서 다시 켤 수 있음)">
                ×
              </button>
            )}
          </span>
        ))}
      {tooltip && h && (
        <div className="tip pc-tip" style={{ left: Math.min(Math.max(h.x + 12, 0), Math.max(0, width - 250)), top: 8 }}>
          <b>
            {intraday
              ? kind === 'tick' && h.b.t2 && h.b.t2 !== h.b.t
                ? `${fmtKstTime(h.b.t)} ~ ${fmtKstTime(h.b.t2)}`
                : fmtKstTime(h.b.t)
              : fmtKstDateTime(h.b.t).slice(0, 10) + (kind === 'week' ? ' 주' : kind === 'month' ? ' 월' : '')}
          </b>
          <div className="pc-ohlc">
            <span>시 {fp(h.b.o)}</span>
            <span>고 {fp(h.b.h)}</span>
            <span>저 {fp(h.b.l)}</span>
            <span>종 {fp(h.b.c)}</span>
            <span>량 {fmtInt(h.b.v)}</span>
            {h.prevClose ? (
              <span className={h.b.c > h.prevClose ? 'gain' : h.b.c < h.prevClose ? 'loss' : ''}>
                {h.b.c >= h.prevClose ? '+' : ''}
                {(((h.b.c - h.prevClose) / h.prevClose) * 100).toFixed(2)}%
              </span>
            ) : null}
          </div>
          <IndicatorLines S={S} i={h.i} />
        </div>
      )}
      {model && model.empty && <div className="empty small">이 구간에 해당하는 봉이 없습니다.</div>}
    </div>
  );
}

const key2digits = (k: IndicatorKey) => (k === 'obv' || k === 'investor' || k === 'program' || k === 'breadth' || k === 'limits' || k === 'highlow' || k === 'funds' || k === 'amount' ? 0 : k === 'macd' || k === 'roc' ? 2 : k === 'trix' ? 3 : 1);

function PriceTag({ x, y, text, cls, sub }: { x: number; y: number; text: string; cls: string; sub?: string }) {
  const w = Math.max(text.length, sub?.length ?? 0) * 7 + 10;
  if (sub)
    return (
      <g className={`pc-tag pc-tag-${cls}`} pointerEvents="none">
        <rect x={x} y={y - 9} width={w} height={32} rx={3} />
        <text x={x + 5} y={y + 4}>
          {text}
        </text>
        <text x={x + 5} y={y + 18} className="pc-tag-sub">
          {sub}
        </text>
      </g>
    );
  return (
    <g className={`pc-tag pc-tag-${cls}`} pointerEvents="none">
      <rect x={x} y={y - 9} width={w} height={18} rx={3} />
      <text x={x + 5} y={y + 4}>
        {text}
      </text>
    </g>
  );
}

/** price-pane overlay values at bar i, one row per group: MAs / Bollinger + VWAP / envelope + channel + SAR / Ichimoku */
function legendRows(S: IndicatorSet, P: IndicatorParams, i: number, includeVwap = false): Legend[][] {
  const rows: Legend[][] = [];
  if (S.ma && maKeys(S).length) rows.push(maKeys(S).map((p) => ({ label: `MA${p}`, color: MA_COLORS[p], value: S.ma![p][i], digits: 0 })));
  const C = OVERLAY_COLOR;
  const r2: Legend[] = [];
  if (S.bb) r2.push({ label: `볼린저(${P.bbPeriod},${P.bbMult}) 상`, color: C.bb, value: S.bb.upper[i], digits: 0 }, { label: '중', value: S.bb.mid[i], digits: 0 }, { label: '하', value: S.bb.lower[i], digits: 0 });
  if (includeVwap && S.vwap) r2.push({ label: 'VWAP', color: C.vwap, value: S.vwap[i], digits: 0 });
  if (r2.length) rows.push(r2);
  const r3: Legend[] = [];
  if (S.env) r3.push({ label: `엔벨로프(${P.envPeriod},${P.envPct}%) 상`, color: C.env, value: S.env.upper[i], digits: 0 }, { label: '하', value: S.env.lower[i], digits: 0 });
  if (S.donchian) r3.push({ label: `채널(${P.donchian}) 상`, color: C.donchian, value: S.donchian.upper[i], digits: 0 }, { label: '하', value: S.donchian.lower[i], digits: 0 });
  if (S.sar) r3.push({ label: 'SAR', value: S.sar.sar[i], digits: 0 });
  if (r3.length) rows.push(r3);
  if (S.ichimoku) {
    const k = S.ichimoku;
    rows.push([
      { label: '전환', color: C.tenkan, value: k.tenkan[i], digits: 0 },
      { label: '기준', color: C.kijun, value: k.kijun[i], digits: 0 },
      { label: '구름 A', value: k.senkouA[i], digits: 0 },
      { label: 'B', value: k.senkouB[i], digits: 0 },
    ]);
  }
  return rows;
}

/** [2026-12-05] height of one row of a hover value box (.pc-fly line-height) - for the leader lines */
const FLY_ROW = 16;

/** [2026-12-05] wrap note lines to `max` px (estimated by `wide`) at spaces, a long word stays whole */
function wrapLines(lines: string[], max: number, wide: (s: string) => number): string[] {
  const out: string[] = [];
  for (const ln of lines) {
    if (wide(ln) <= max) {
      out.push(ln);
      continue;
    }
    let cur = '';
    for (const word of ln.split(' ')) {
      const next = cur ? `${cur} ${word}` : word;
      if (cur && wide(next) > max) {
        out.push(cur);
        cur = word;
      } else cur = next;
    }
    if (cur) out.push(cur);
  }
  return out;
}

/** [2026-12-18] the volume pane's name strip */
function VolLegend({ x, y, vol }: { x: number; y: number; vol?: number }) {
  return (
    <text x={x} y={y} className="pc-legend pc-legend-halo" pointerEvents="none">
      거래량 {fmtInt(vol)}
    </text>
  );
}

/** [2026-12-18] every price-pane overlay value at bar i on one line (VWAP included); short = labels without their parameters */
function summaryRow(S: IndicatorSet, P: IndicatorParams, i: number, short: boolean): (Legend & { group?: boolean })[] {
  if (i < 0) return [];
  return legendRows(S, P, i, true).flatMap((row) =>
    row.map((l, k) => ({ ...l, label: short ? l.label.replace(/\([^)]*\)/, '') : l.label, group: k === 0 })),
  );
}

/** indicator values of bar i (tooltip / data panel) */
export function IndicatorLines({ S, i }: { S: IndicatorSet; i: number }) {
  const v = (s: Series | undefined, d = 1) => fmtNum(s?.[i], d);
  return (
    <>
      {S.ma && maKeys(S).length > 0 && <div className="pc-ind">{maKeys(S).map((p) => `MA${p} ${v(S.ma![p], 0)}`).join(' · ')}</div>}
      {S.bb && (
        <div className="pc-ind">
          BB 상 {v(S.bb.upper, 0)} · 중 {v(S.bb.mid, 0)} · 하 {v(S.bb.lower, 0)}
        </div>
      )}
      {S.vwap && <div className="pc-ind">VWAP {v(S.vwap, 0)}</div>}
      {S.ichimoku && (
        <div className="pc-ind">
          일목 전환 {v(S.ichimoku.tenkan, 0)} · 기준 {v(S.ichimoku.kijun, 0)} · 선행A {v(S.ichimoku.senkouA, 0)} · 선행B {v(S.ichimoku.senkouB, 0)}
        </div>
      )}
      {S.rsi && (
        <div className="pc-ind">
          RSI {v(S.rsi.rsi)} · 시그널 {v(S.rsi.signal)}
        </div>
      )}
      {S.macd && (
        <div className="pc-ind">
          MACD {v(S.macd.macd, 2)} · 시그널 {v(S.macd.signal, 2)} · 히스토 {v(S.macd.hist, 2)}
        </div>
      )}
      {S.adx && (
        <div className="pc-ind">
          ADX {v(S.adx.adx)} · DI+ {v(S.adx.diPlus)} · DI- {v(S.adx.diMinus)}
        </div>
      )}
      {S.stoch && (
        <div className="pc-ind">
          Stoch %K {v(S.stoch.k)} · %D {v(S.stoch.d)}
        </div>
      )}
      {S.williams && (
        <div className="pc-ind">
          Williams %R {v(S.williams.r)} · %D {v(S.williams.d)}
        </div>
      )}
      {S.mfi && <div className="pc-ind">MFI {v(S.mfi)}</div>}
      {S.obv && (
        <div className="pc-ind">
          OBV {v(S.obv.obv, 0)} · MA {v(S.obv.ma, 0)}
        </div>
      )}
      {S.env && (
        <div className="pc-ind">
          엔벨로프 상 {v(S.env.upper, 0)} · 중 {v(S.env.mid, 0)} · 하 {v(S.env.lower, 0)}
        </div>
      )}
      {S.donchian && (
        <div className="pc-ind">
          가격채널 상 {v(S.donchian.upper, 0)} · 하 {v(S.donchian.lower, 0)}
        </div>
      )}
      {S.sar && <div className="pc-ind">SAR {v(S.sar.sar, 0)}</div>}
      {S.cci && <div className="pc-ind">CCI {v(S.cci)}</div>}
      {S.atr && <div className="pc-ind">ATR {v(S.atr)}</div>}
      {S.roc && (
        <div className="pc-ind">
          ROC {v(S.roc.roc, 2)} · 시그널 {v(S.roc.signal, 2)}
        </div>
      )}
      {S.trix && (
        <div className="pc-ind">
          TRIX {v(S.trix.trix, 3)} · 시그널 {v(S.trix.signal, 3)}
        </div>
      )}
      {S.disparity && <div className="pc-ind">이격도 {v(S.disparity)}</div>}
      {S.psy && <div className="pc-ind">심리도 {v(S.psy)}</div>}
    </>
  );
}
