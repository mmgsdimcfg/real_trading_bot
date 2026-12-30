/*
 * Update log
 * - [2026-12-30] type=fix - (user 2026-12-30: holdings differed from the 잔고 window) the head lines and the
 *   chart's 보유 평단 follow the account's holdings (계좌 보유 N주 · 평단, shares bought by hand too); a holding the account no longer has is not shown
 * - [2026-12-29] type=feat owner=claude - (user: 종목별 빈 틱 채우기 표시) a badge says what the fill of this symbol's holes is doing
 * - [2026-12-24] type=fix - (agy P3) a skip line newer than the last judged bar (judged earlier, then the price crossed a tick band
 *   / the per-order cap) is shown above 마지막 판정 too - it showed only when there was no judged bar at all
 * - [2026-12-24] type=fix - (user 2026-12-24 "매수 판정 부분이 종목별로 비어 있다") a symbol r003 skipped before judging (VWAP live
 *   tick cost >= VWAP_LIVE_MAX_TICK_PCT / one share over the per-order cap) shows the bot's reason (left panel + ✕ dots on 공통 안전
 *   조건) instead of "대상 종목이 아니거나 아직 판정 전" - it is a target; the bot logs the skip only, no strategy_eval row
 * - [2026-12-21] type=fix - (user) the symbol list: 자동 = the union of the four methods' targets (+ held symbols), VRM = the VRM
 *   targets (running list, VRM_TARGET_CODES) - 자동 / VRM listed every watched symbol (the reserves too)
 * - [2026-12-21] type=fix - (user: 제어 창 VRM 실전 매매인데 타임라인은 가상) the VRM badge was always '가상' (paper-only days): now the
 *   control card's state (useVrmBoard -> vrmBadge: 실제 / 가상 / 실제 · 매수 없음 / 꺼짐 / 확인 안 됨, tooltip = the card's lines)
 * - [2026-12-20] type=feat - (user 2026-12-20) "VWAP 회복 모멘텀" tab (server r038, paper only; a side method of its own, not one of
 *   the stored timeline methods): its trace (strategy_eval_vrm) on the buy-judgement chart with the failed condition names, its
 *   paper trades (vrm_paper) as markers. Every symbol is listed (it judges the whole watchlist)
 * - [2026-12-13] type=fix - (user A plan, Codex 13th re-review) bot running / stopped / not known from botRunningOf (shared/strategy),
 *   the same reading as the summary: a status without its running field is the running bot's (was: !!status.running = stopped)
 * - [2026-12-13] type=fix - (user 2026-12-13: loading a past day added the replay controls and moved the top row) the top row is a
 *   grid: method picker on the left and the date menu on the right never move; the rule notes sit between them; the replay controls
 *   (실시간으로, ⏮ ... 전체) take the middle when everything fits on one row (measured), else a row of their own below
 * - [2026-12-08] type=feat - (user 2026-12-08) price chart head: the source note sits on the right of the toggle row in two lines
 *   (source / bars, then the note) instead of a row of its own - the chart starts higher
 * - [2026-12-07] type=fix - (user 2026-12-07: buy dot green here, red on the price chart) fill marks in their own colours on every
 *   chart - buy cyan, sell magenta (--fill-buy / --fill-sell; red / blue stay gain / loss, kept for a sell label's text); dots and
 *   the first two label lanes in a 62 px band above the plot, so they no longer cover the evaluation dots.
 * - [2026-12-07] type=fix - (user 2026-12-07, later the same day) every fill of every method (real / paper, buy / sell) gets the dot
 *   above the plot + leader line + lane label (labels never overlap; lines under the label boxes, dots in two rows when close);
 *   buys hollow, sells filled red / blue by result; both evaluation charts get a 30 px top band for the dots.
 * - [2026-12-07] type=fix - (user 2026-12-07) paper sells: a dot at the top of each evaluation chart where the paper sell
 *   happened, a leader line to its label, the label shows the exit (익절 / 손절 / 시간) and is red for a profit, blue for a loss (the
 *   sell line too); 확대 centres on the part of the shown span that has data (from the whole 08:00 - 20:00 day it zoomed into the
 *   empty afternoon and the charts went blank: "이 구간에 해당하는 봉이 없습니다")
 * - [2026-12-05] type=feat - (user 2026-12-05) 축소 / 확대 buttons next to 보기 범위 (x2 around the middle of the shown span, down to
 *   5 min) and, while zoomed, a horizontal scroll bar under them that moves the span over the day - the evaluation charts and the
 *   price chart follow it (the same zoom as Ctrl+wheel on the price chart, any bar kind now)
 * - [2026-12-05] type=fix - (user 2026-12-05: another day loaded, the price chart stayed at "불러오는 중") the price request is run
 *   again with the same key when the method / connection changes; the first answer was dropped as stale and, with no second answer,
 *   the 45 s wait found the cached answer and returned without drawing it. A late answer for the chart still asked for draws now,
 *   and the wait draws a cached answer instead of keeping the loading line
 * - [2026-12-04] type=fix - (user 2026-12-04: VWAP buy-judgement chart empty before 09:00) the "no evaluations yet" notice no longer
 *   promises VWAP pre-market judging (r001 VWAP_LIVE_NXT_PRE is off by default since 2026-12-03): live buys are judged from 09:00
 * - [2026-12-01] type=fix - (user 2026-12-01: Edge AI / VWAP tabs showed every y축 항목 checked with "이 종목 평가된 항목만") useRowPick
 *   kept the rule tab's hidden keys while the method's trace loaded - none matched, so all rows showed. Kept per tab + row set now;
 *   a tab with nothing kept shows "평가 기록 불러오는 중" (no rows) until its evaluations arrive
 * - [2026-12-01] type=feat - (user 2026-12-01) the buy / sell evaluation charts follow the number of rows shown (y축 항목, tab, 이 종목
 *   평가된 항목만): dragging the grip sets the height of one row (layout.buyRowH / sellRowH) instead of a fixed height; double-click
 *   = default again. A fixed height dragged before (buyH / sellH) is no longer used
 * - [2026-12-01] type=feat - (user 2026-12-01) the Edge AI / VWAP tabs get the rule tab's "y축 항목" picker on the buy-judgement and the
 *   sell chart (check boxes, 모두 표시, 이 종목 평가된 항목만) - one set of picks per method (store sidePick), the rule picks unchanged
 * - [2026-11-30] type=fix - (user 2026-11-30) fill labels of the buy / sell charts overlapped ("매수 ≈153,900 (주문가)" over
 *   "매도 ..."): drawn by markerLabels in lanes (layoutLanes), left of the line near the right edge, under the dots
 * - [2026-11-30] type=feat - (user 2026-11-30) 매수 평가 head: the method's buys today (real / paper, the last one vs the last bar),
 *   the rule's deepest condition reached today and the same holding line as 매도 평가
 * - [2026-11-30] type=feat - (user 2026-11-30) 매도 평가 follows the method shown: its title / legend / empty text name the method, the
 *   head shows the method's holding (rule: position valued at the last bar, side: the bot's check with the gap to tp / sl, paper:
 *   entry and the gap to its tp / sl prices), a holding bought by another method says so with a button to that tab (sellHolder),
 *   tp / sl lines on the price chart (PriceChart levels), side sell rows split by the exit reason, the fills table gives a side
 *   sell its own exit reason, 가상 / 직접 and the minutes held
 * - [2026-11-30] type=feat - (user 2026-11-30) method tabs: 자동 marks no method tab as chosen - the tabs of the methods that have the
 *   symbol as a target are outlined (member) and 자동 shows the symbol's own method (methodMembership); a method tab lists / walks only
 *   that method's target symbols (SymbolPicker / AutoView `only`); the buy-judgement panel follows the method shown
 * - [2026-11-04] type=feat - Timeline of the selected symbol: x = KST time, y = depth reached in the buy pipeline (condition order),
 *   dot color/shape = result, buy/sell fills as vertical markers; hovering a dot shows the raw log line. Sell evaluations get their
 *   own strip below (one y-scale per chart)
 * - [2026-11-05] type=feat - Sell strip: new bottom row '평가 제외' (condKey 'PREP') for [HOLD SKIP] status dots - positions whose sell
 *   conditions are skipped (e.g. NOT_TODAY_BUY_POSITION); before this, such symbols showed an empty timeline
 * - [2026-11-05] type=feat - Price chart between the buy and sell evaluation charts (PriceChart): tick bars (N ticks), minute bars
 *   (M minutes), daily / weekly / monthly bars. Tick/minute bars use the buy chart's time domain and ticks so candles line up with
 *   the evaluation dots; D/W/M end at the viewed day. Reloaded with every snapshot while the day is live
 * - [2026-11-06] type=feat - Indicator toggles (볼린저 / 일목 / RSI / MACD / ADX, bot periods in the tooltips); tick/minute requests ask
 *   for the previous trading day's bars as indicator warm-up while any indicator is on; the chart box grows with the panes
 * - [2026-11-06] type=feat - All indicators of the chart tab available here too (shared IndicatorToggles); the bot's warm-up window
 *   (warmBot) is passed so the bot's indicators match r003
 * - [2026-11-07] type=feat - Past-day replay: tick/minute bars that start after the replay time are hidden (barsUpTo); the
 *   evaluation dots and trades already come cut from the replay snapshot. The time axis ends at the replay time, so it keeps
 *   moving through stretches without events (r003 stopped)
 * - [2026-11-07] type=fix - The time axis also covers the day's tick / minute bars (it ended at the symbol's last evaluation, so
 *   later bars could not be seen); "보기 범위" (전체 / 2시간 / 1시간 / 30분) + a slider to move the window left and right, shared by
 *   the buy-evaluation and price charts
 * - [2026-11-07] type=feat - Sell fill markers show the sell price and return ("매도 22,450 (+1.43%) <reason>"), like the buy price
 * - [2026-11-07] type=feat - Price chart twice as tall (TL_SCALE: price + volume area 300 -> 600 px, indicator panes 84 -> 168 px)
 * - [2026-11-07] type=feat - Buy chart y-axis rows can be hidden ("y축 항목" popover: per-row checkboxes, 모두 표시, 이 종목 평가된 항목만);
 *   hidden rows and their dots are left out, the remaining rows close up and the chart gets shorter. Kept per PC (localStorage)
 * - [2026-11-08] type=feat - Heights set by dragging (store layout, kept per PC): grip bars under the buy / sell evaluation charts,
 *   handles on the bottom edge of the price area and of each indicator pane (PriceChart onResizePane); double-click = default size.
 *   The y-axis row list follows the evaluation order, which the server numbers _001.._025 since 2026-11-08
 * - [2026-11-08] type=feat - Sell chart gets the same "y축 항목" picker (YPick: check boxes, 모두 표시, 이 종목 평가된 항목만 - sell
 *   events and sell fills); hidden rows close up and the default height follows the row count
 * - [2026-11-08] type=feat - "이 종목 평가된 항목만" is a checkbox (kept per PC): while checked, the shown rows follow the selected
 *   symbol and change with it (the old button picked the rows once, for the symbol selected at the click). "모두 표시" or
 *   changing a row by hand unchecks it and continues from the rows shown at that moment
 * - [2026-11-08] type=merge - Ubuntu (YPick shared by both charts, sell picker, heights) + Windows ("이 종목 평가된 항목만" checkbox
 *   that follows the selected symbol): the checkbox mode is now useRowPick and works on the buy and the sell chart
 * - [2026-11-11] type=feat - Hover details of the buy / sell evaluation charts move to a dock (TipDock) with the reason in Korean
 *   (shared/reasonKo) + the code + the raw line; the floating tooltip no longer covers the dots
 * - [2026-11-11] type=feat - The dock sits under its evaluation chart (between it and the price chart) as a full-width strip, and the
 *   hovered evaluation time drives the price chart's crosshair (PriceChart hoverTime) so both charts stay in sync
 * - [2026-11-12] type=feat - (1) Clicking a dot of the buy / sell evaluation chart pins it: the dock keeps showing that dot
 *   (marked 고정) after the mouse leaves, a line marks its time, a click on empty space or the ✕ releases it; hovering another
 *   dot shows that one while the mouse is on it (2) the crosshair is linked both ways: hovering the price chart (tick / minute
 *   bars) draws a vertical line at that bar's time on the buy and sell evaluation charts - before, only the evaluation charts
 *   drove the price chart
 * - [2026-11-12] type=feat - zoom: the price chart's wheel / drag selection sets a time span that all three charts follow
 *   (전체 보기 or a double click on the price chart resets it); time ticks adapt to the span (30 min ... 1 min); the buy
 *   evaluation chart is as tall as its rows need (one row no longer takes 200 px)
 * - [2026-11-16] type=feat - Symbols r003 does not quote (holdings outside the watch list) show the KIS price the store asks for
 *   (store quotes, source 'kis') - live day only
 * - [2026-11-16] type=feat - Quote line next to the symbol: price / change / rate + open, high, low, volume, traded value (PriceTag detail)
 * - [2026-11-16] type=feat - The time axis spans the whole trading session of the day from the start (NXT symbol 08:00 - 20:00,
 *   KRX 09:00 - 15:30): at the open the buy evaluation and price charts no longer stretch the first minutes over the full width,
 *   they fill in from the left at the scale of the finished day. Events / bars outside the session still widen the axis
 * - [2026-11-17] type=fix - Hover / click on the buy and sell evaluation charts picks the dot nearest the cursor (pixel distance
 *   with the drawn axis scales, within 18 px) - recharts' activePayload named another row's dot at the same time (cursor on _022,
 *   dock showed _020). The hovered dot gets a ring, a pinned dot an accent ring, and a pinned dot stays in the dock while the
 *   mouse moves over other dots (click another dot to re-pin, empty space or ✕ to release)
 * - [2026-11-18] type=feat - One time axis for every symbol: the frame is always 08:00 - 20:00 (the NXT day), so switching symbols
 *   keeps the same x positions. A KRX-only symbol shows its evaluations and price bars of the KRX session (09:00 - 15:30) only -
 *   r003's pre-open SKIP rows (can_trade_code_now=False) and KRX pre-open prints are left out
 * - [2026-11-18] type=perf - The price chart of a symbol / chart size seen before is drawn at once from the renderer's memory
 *   (dataCache, key = day/code/kind/size/warm-up/NXT) and refreshed in the background - a symbol switch no longer waits for the
 *   main process / server before drawing
 * - [2026-11-19] type=perf - Price request / dataCache key from prefetch.ts (timelinePriceFetch): the background fetch keeps every
 *   watched symbol's bars and events fresh, so opening the tab or switching symbols draws current data at once
 * - [2026-11-20] type=fix - Price chart hints: Ctrl + wheel zooms the time axis (a plain wheel scrolls the view)
 * - [2026-11-20] type=feat - 자동 보기 (AutoView) next to the symbol picker - steps through the target symbols every N s
 * - [2026-11-20] type=feat - 운용 시간 (user 2026-11-20): regular session only (r001 ENABLE_NXT_SESSION off) -> the x axis is 09:00 - 15:30
 *   and every symbol shows only what falls in it (NXT minutes / events left out); NXT on -> 08:00 - 20:00 as before
 * - [2026-11-27] type=feat - 매매 방식 탭 (user 2026-11-27: "타임라인은 실행 중인 매매 방식의 데이터를"): 규칙 매매 / Edge AI 매매 /
 *   VWAP 매매, each with what it does now (실제 / 가상 / 꺼짐). 자동 = the side strategy that holds or ordered the symbol, else
 *   the method placing real orders, else the one running paper; a click keeps the chosen tab. The rule tab is the view as it
 *   was. An Edge AI / VWAP tab draws the same three charts from that method's own records: the stage each judged 1-minute bar
 *   stopped at (server r030 trace) + the signal / order / not-bought lines, the price chart with only that method's fills (paper
 *   trades too), and the holding checks / exits; a status line says the holding, the last judged bar and why new buys are
 *   stopped. Zoom, hover dock, pinning and the linked crosshair work as before
 * - [2026-11-27] type=feat - Trade table: column widths adjustable by dragging a header edge (useColWidths)
 * - [2026-11-30] type=fix - Edge AI / VWAP buy-judgement chart stayed empty on the live day: the trace answer came after the next
 *   snapshot (2 s) had cancelled its request, every time. Answers are now kept while the same day / method / symbol is shown, one
 *   read at a time. The "no trace" note says why (nothing judged yet today - real buys from 09:00 - or none for this symbol)
 * - [2026-11-30] type=feat - Rule tab: a symbol outside the rule trade's targets (r003 [TARGET] line, mapping NOT_RULE_TARGET) gets a
 *   badge - its buy conditions are never evaluated, so only the 준비 ([CHECK]) dots follow
 * - [2026-11-30] type=feat - A backup symbol of the watchlist (engine: r003 [WL SPLIT] backup_codes) gets a badge on every tab - r003
 *   does not poll it, so no method judges it until [ACT PROMOTE]
 * - [2026-12-07] type=feat - Rule tab (user 2026-12-07): after the rule trade's regular-session new-buy close (r001
 *   RULE_REGULAR_NO_BUY_AFTER, r003 [TARGET] line -> RULE_BUY_CLOSED) a badge says the buy conditions are no longer evaluated
 * - [2026-12-07] type=feat - Edge AI / VWAP tab (user 2026-12-07): "신규 매수 마감 HH:MM 이후 - 보유 종목 청산만" once the bot said
 *   ENTRY_WINDOW_CLOSED today (the fresh-only 신규 매수 중단 line vanished 11 min after the last repeat, so after ~15:20 nothing said why)
 */

import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { timelinePriceFetch } from '../prefetch';
import { botRunningOf, strategyModeKo, strategyModes, strategyOfTrade, TRADE_STRATEGIES, TRADE_STRATEGY_KO, type TradeStrategy } from '../../../shared/strategy';
import { blockReasonKo, entryClosedAt, SIDE_STRATEGY_KO, type SideStrategy, type StrategyEvent } from '../../../shared/strategyEvents';
import { methodMembership, parseDayTargets, runNotes, runStartMs, targetsInUse, type MethodTargets } from '../../../shared/methodUnits';
import { defaultTimelineMethod, evalRowFields, evalRowKo, evalSkipKo, exitReasonKo, holdLevels, paperTradesAsTrades, sideTimeline, type StrategyEvalRowX } from '../../../shared/sideTimeline';
import type { PaperTrade } from '../../../shared/paper';
import { PriceTag } from '../components/PriceTag';
import { NxtMark } from '../components/NxtTag';
import { CartesianGrid, Customized, ReferenceDot, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from 'recharts';
import { reasonKo } from '../../../shared/reasonKo';
import { useStore } from '../store';
import { useVrmBoard } from '../components/VrmBoardCard';
import { vrmBadge } from '../../../shared/vrm';
import { ColGrip, ColGroup, ColReset, colTable, useColWidths, ColTr } from '../components/useColWidths';
import { SymbolPicker } from '../components/SymbolPicker';
import { usePendingSymbols } from '../pendingSymbols';
import { AutoView } from '../components/AutoView';
import { condTitle, fmtInt, fmtKrw, pnlClass, sortedConds, tradeTip } from '../lib';
import { netTrades, pnlKrw as feePnlKrw, pnlPct as feePnlPct } from '../../../shared/fees';
import { paperTradesFor, EDGE_BASIS_VIEW_KEY, EDGE_BASIS_VIEW_KO, edgeBasisViewOf, edgeBookOf, type EdgeBasisView } from '../../../shared/paper';
import { accountRow, fitHolding } from '../../../shared/accountHold';
import { levelGapKo, sellHolder } from '../../../shared/sellHolder';
import { layoutLanes, textWidth } from '../../../shared/labelLanes';
import { condKeyOf } from '../../../shared/mapping';
import { fmtKstTime, kstDayRange, shownSessionRange } from '../../../shared/time';
import { nxtSessionOn } from '../../../shared/control';
import type { EvalEvent, Trade } from '../../../shared/types';
import { MIN_SIZES, TICK_SIZES, type ChartKind, type PriceResponse } from '../../../shared/price';
import { fillPollMs, fillText, fillTitle } from '../../../shared/tickFill';
import { LABEL_COL, OSC_PANE_H, PLOT_RIGHT, PRICE_PANE_H, PriceChart, chartHeight } from '../components/PriceChart';
import { HeightGrip } from '../components/HeightGrip';

/** the timeline's price chart is twice the default size (price + volume area and every indicator pane) */
const TL_SCALE = 2;
const TL_OSC_H = OSC_PANE_H * TL_SCALE;
const TL_PRICE_H = PRICE_PANE_H * TL_SCALE;
/** buy / sell evaluation chart heights: default of the sell chart, drag limits of both */
const SELL_DEFAULT_H = 300;
const GRIP_MIN = 120;
const GRIP_MAX = 1600;
// [2026-12-01] evaluation chart height = base (axis, margins) + rows x row height
const BUY_BASE_H = 92;
const BUY_ROW_H = 16;
const SELL_BASE_H = 70;
const SELL_ROW_H = 14;
const ROW_H_MIN = 6;
const ROW_H_MAX = 80;
const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
/** [2026-12-03] the price answer is waited for this long before the loading line gives way to a message (a late answer still draws) */
const PRICE_WAIT_MS = 45000;
/** [2026-12-03] (user 2026-12-03: the row labels were cut - "_012 최소 변동성(ATR") the y-axis of the evaluation charts is as wide as
 *  its longest label (estimated at fontSize 10: ~10 px for a Hangul / wide glyph, ~6 px otherwise), between these bounds; the
 *  price chart's plot starts at the same x so the three charts keep one time axis */
const Y_AXIS_MIN = 150;
const Y_AXIS_MAX = 340;
const labelPx = (s: string) => [...s].reduce((w, ch) => w + (/[ᄀ-ᇿ　-鿿가-힯＀-￯]/.test(ch) ? 10 : 6), 0);
export const yAxisWidth = (labels: string[]) => clamp(Math.ceil(Math.max(0, ...labels.map(labelPx)) + 14), Y_AXIS_MIN, Y_AXIS_MAX);
import { IndicatorToggles } from '../components/IndicatorToggles';
import { ReplayBar } from '../components/ReplayBar';
import { barsUpTo } from '../../../shared/replay';
import { peek, put } from '../dataCache';

const KIND_LABEL: [ChartKind, string][] = [
  ['tick', '틱봉'],
  ['min', '분봉'],
  ['day', '일봉'],
  ['week', '주봉'],
  ['month', '월봉'],
];
const SOURCE_LABEL: Record<string, string> = { ticks: '체결 틱', min1: '1분봉 (10초 파일)', daily: '일봉 파일' };

interface Pt {
  x: number;
  y: number;
  ev: EvalEvent;
}

/** [2026-11-17] pixel scales of an evaluation chart (captured from recharts while it draws) */
type Scales = { x: (v: number) => number; y: (v: number) => number };
/** a dot is picked only when the cursor is within this many pixels of it */
const PICK_R = 18;

/** recharts <Customized> renderer that only records the axis scales of the chart into `ref` (draws nothing) */
function scaleGrabber(ref: { current: Scales | null }) {
  return (props: unknown) => {
    const p = props as { xAxisMap?: Record<string, { scale?: (v: number) => number }>; yAxisMap?: Record<string, { scale?: (v: number) => number }> };
    const xa = Object.values(p.xAxisMap || {})[0];
    const ya = Object.values(p.yAxisMap || {})[0];
    if (xa?.scale && ya?.scale) ref.current = { x: xa.scale, y: ya.scale };
    return null;
  };
}

/**
 * [2026-11-17] The dot under the cursor. recharts' activePayload of a multi-series ScatterChart is not the dot under the mouse
 * (it could name a dot of another row at the same time - e.g. _020 while the cursor was on _022), so the nearest shown dot in
 * pixel space is chosen here; none within PICK_R -> null.
 */
function nearestPt(e: unknown, pts: Pt[], scales: Scales | null): Pt | null {
  const m = e as { chartX?: number; chartY?: number } | null;
  if (!m || m.chartX == null || m.chartY == null || !scales) return null;
  let best: Pt | null = null;
  let bestD = PICK_R * PICK_R;
  for (const p of pts) {
    const dx = scales.x(p.x) - m.chartX;
    const dy = scales.y(p.y) - m.chartY;
    const d = dx * dx + dy * dy;
    if (d <= bestD) {
      bestD = d;
      best = p;
    }
  }
  return best;
}

const SERIES: { key: EvalEvent['result']; label: string; color: string; shape: 'circle' | 'cross' | 'diamond' | 'square' }[] = [
  { key: 'fail', label: '✕ 막힘', color: 'var(--st-fail)', shape: 'cross' },
  { key: 'hold', label: '… 대기', color: 'var(--st-hold)', shape: 'diamond' },
  { key: 'pass', label: '✓ 통과/주문', color: 'var(--st-pass)', shape: 'circle' },
  { key: 'info', label: '· 정보', color: 'var(--st-idle)', shape: 'square' },
];

/**
 * Rows shown on an evaluation chart. Normal mode: the user's hidden list. "이 종목 평가된 항목만" (evalOnly): the hidden rows follow the
 * selected symbol (rows without an evaluation for it), recomputed on every symbol change; until the new symbol's timeline arrives
 * (ready=false) the previous rows stay, so the chart does not flash all rows. evalOnly on a symbol without evaluations shows no rows.
 */
/** [2026-12-01] (user 2026-12-01: the Edge AI / VWAP tabs showed every row checked with "이 종목 평가된 항목만") the kept rows belong
 *  to one row set: switching from the rule tab to a method tab kept the rule tab's hidden keys (_001 ...) while the method's trace
 *  was still loading - none of them is a method row, so every row showed checked. Kept per row set now; a row set with nothing
 *  kept yet shows no rows and `loading` until its evaluations arrive */
function useRowPick(rows: Row[], hidden: string[], evalOnly: boolean, evaluated: Set<string>, ready: boolean, scope: string) {
  const evalHiddenRef = useRef<{ sig: string; keys: string[] } | null>(null);
  // scope = the tab (the Edge AI and VWAP sell rows are the same keys)
  const sig = useMemo(() => `${scope}:${rows.map((r) => r.key).join('|')}`, [rows, scope]);
  const { hiddenKeys, loading } = useMemo(() => {
    if (!evalOnly) return { hiddenKeys: hidden, loading: false };
    if (ready) {
      evalHiddenRef.current = { sig, keys: rows.filter((r) => !evaluated.has(r.key)).map((r) => r.key) };
      return { hiddenKeys: evalHiddenRef.current.keys, loading: false };
    }
    const kept = evalHiddenRef.current;
    if (kept && kept.sig === sig) return { hiddenKeys: kept.keys, loading: false }; // same rows, next symbol on the way
    return { hiddenKeys: rows.map((r) => r.key), loading: true };
  }, [evalOnly, hidden, ready, rows, sig, evaluated]);
  const shownRows = useMemo(() => {
    const hide = new Set(hiddenKeys);
    const shown = rows.filter((r) => !hide.has(r.key));
    return shown.length || evalOnly ? shown : rows;
  }, [rows, hiddenKeys, evalOnly]);
  return { hiddenKeys, shownRows, loading };
}

type Row = { key: string; label: string };

/** "y축 항목" popover of an evaluation chart: per-row check boxes, 모두 표시, 이 종목 평가된 항목만 (checkbox that follows the selected
 *  symbol); "모두 표시" or changing a row by hand ends that mode and continues from the rows shown now. List top-down = chart top-down */
function YPick(props: {
  side: string;
  rows: Row[];
  shown: number;
  /** rows hidden right now (useRowPick hiddenKeys) */
  hidden: string[];
  setHidden: (keys: string[]) => void;
  evalOnly: boolean;
  setEvalOnly: (on: boolean) => void;
  evaluated: Set<string>;
  /** [2026-12-01] evalOnly and this symbol's evaluations not read yet (useRowPick loading) */
  loading?: boolean;
}) {
  const { side, rows, shown, hidden, setHidden, evalOnly, setEvalOnly, evaluated, loading } = props;
  return (
    <>
      <details className="ypick">
        <summary>
          y축 항목 ({shown}/{rows.length}) ▾
        </summary>
        <div className="ypick-panel">
          <div className="actions">
            <button
              className="mini"
              onClick={() => {
                setEvalOnly(false);
                setHidden([]);
              }}
            >
              모두 표시
            </button>
            <label className="check" title={`체크하면 종목을 바꿀 때마다 그 종목의 ${side} 평가 로그에 나온 항목만 표시합니다`}>
              <input type="checkbox" checked={evalOnly} onChange={(e) => setEvalOnly(e.target.checked)} />
              <span>이 종목 평가된 항목만</span>
            </label>
          </div>
          {[...rows].reverse().map((r) => (
            <label key={r.key} className="check ypick-row">
              <input
                type="checkbox"
                checked={!hidden.includes(r.key)}
                onChange={(e) => {
                  // picking rows by hand ends the per-symbol mode and starts from the rows shown now
                  setEvalOnly(false);
                  setHidden(e.target.checked ? hidden.filter((k) => k !== r.key) : [...hidden, r.key]);
                }}
              />
              <span className={loading || evaluated.has(r.key) ? '' : 'muted'}>{r.label}</span>
            </label>
          ))}
          {loading && <p className="muted small">이 종목의 {side} 평가 기록을 불러오는 중입니다 - 도착하면 평가된 항목만 표시합니다.</p>}
          <p className="muted small">숨긴 항목의 점은 표시하지 않습니다. 흐린 글자 = 이 종목에서 평가 로그가 없는 항목.</p>
        </div>
      </details>
      {evalOnly && loading && <span className="muted small">{side} 평가 기록 불러오는 중…</span>}
      {evalOnly && !loading && shown === 0 && <span className="muted small">이 종목은 {side} 평가 기록이 없습니다.</span>}
    </>
  );
}

/** [2026-11-11] hover details are shown in a dock beside the chart (TipDock) - a floating tooltip covered the dots around the cursor */
function TipDock({ pt, side, pinned }: { pt: Pt | null; side: '매수' | '매도'; pinned?: boolean }) {
  const conditions = useStore((s) => s.conditions);
  // [2026-12-08] (user 2026-12-08) a click on the raw log line opens it in a popup ([2026-12-09] the panel box grows with the whole text)
  const [full, setFull] = useState<string | null>(null);
  if (!pt) {
    return (
      <div className="tip-dock">
        <div className="muted small">매수 판정 / 매도 평가 차트의 점 위에 마우스를 올리면 여기에 로그 원문이 나옵니다. 점을 누르면 고정됩니다. 세로 점선: 매수 / 매도 체결</div>
      </div>
    );
  }
  const ev = pt.ev;
  return (
    <div className={`tip-dock ${pinned ? 'pinned' : ''}`}>
      <dl className="tl-kv">
        {/* [2026-12-09] (user 2026-12-09) time, side and stage on one row: the panel fits without scrolling */}
        <div title={`[${ev.tag}]`}>
          <dt className="mono">
            {fmtKstTime(ev.ts)} · {side}
          </dt>
          <dd>
            {ev.rowLabel ?? condTitle(conditions, ev.side, ev.condKey)}
            {ev.sub ? ` / ${ev.sub}` : ''}
          </dd>
        </div>
      </dl>
      <span className="reason-ko">{ev.ko ?? (reasonKo(ev.reason) || ev.reason)}</span>
      {ev.reason && <span className="muted small mono tl-reason">{ev.reason}</span>}
      <pre className="raw" onClick={() => setFull(ev.raw)} title="누르면 원문 전체를 봅니다">
        {ev.raw}
      </pre>
      {full !== null && (
        <div className="tl-raw-pop" onClick={() => setFull(null)}>
          <div onClick={(e) => e.stopPropagation()}>
            <div className="tl-raw-pop-h">
              <b>로그 원문 · {fmtKstTime(ev.ts)}</b>
              <button className="small" onClick={() => void navigator.clipboard.writeText(full)}>
                복사
              </button>
              <button className="small" onClick={() => setFull(null)}>
                닫기
              </button>
            </div>
            <pre>{full}</pre>
          </div>
        </div>
      )}
    </div>
  );
}

/** stable empty list (memo inputs) */
const NO_EVENTS: EvalEvent[] = [];
const NO_SIDE: StrategyEvent[] = [];
const NO_TRADES: Trade[] = [];
/** a "new buys stopped" note counts as current while it was repeated within this time (the bot repeats it every 10 minutes) */
const BLOCK_NOTE_FRESH_MS = 11 * 60 * 1000;

/** [2026-12-08] left panel width (dragged on the splitter, kept in localStorage) */
const SIDE_W_KEY = 'autoboth.tl.sideW';
const SIDE_W_DEFAULT = 290;
/** [2026-12-13] top row: horizontal padding (both sides), column gap; the replay controls: their gap, the separator, the slider's
 *  least width to go on one row / to stay there (styles.css .tl-top .replay-ctl / .replay-sep / .tl-top.one-row .replay-track) */
const TOP_PAD = 24;
const TOP_GAP = 12;
const TOP_CTL_GAP = 6;
const TOP_SEP_W = 9;
const TOP_TRACK_MIN = 220;
const TOP_TRACK_KEEP = 120;
const SIDE_W_MIN = 240;
const SIDE_W_MAX = 520;
type JumpKey = 'buy' | 'price' | 'osc' | 'sell';

/** showReplay: the replay / date controls sit in the timeline's top row (the app does not draw its ReplayBar above this view) */
export function TimelineView({ showReplay = true }: { showReplay?: boolean } = {}) {
  const tlCols = useColWidths('autoboth.cols.tlCols', 6);
  const snap = useStore((s) => s.snapshot);
  const conditions = useStore((s) => s.conditions);
  const selected = useStore((s) => s.selected);
  const timeline = useStore((s) => s.timeline);
  const status = useStore((s) => s.status);
  const nxtOn = useStore((s) => nxtSessionOn(s.control.nxt));
  const chart = useStore((s) => s.chart);
  const setChart = useStore((s) => s.setChart);
  const [price, setPrice] = useState<PriceResponse | null>(null);
  const [priceLoading, setPriceLoading] = useState(false);
  const reqSeq = useRef(0);
  /** hovered dots of the buy / sell charts (shown in the docks beside them) */
  const [hovBuy, setHovBuy] = useState<Pt | null>(null);
  const [hovSell, setHovSell] = useState<Pt | null>(null);
  /** [2026-11-12] dots pinned by a click (shown in the dock while nothing is hovered) */
  const [pinBuy, setPinBuy] = useState<Pt | null>(null);
  const [pinSell, setPinSell] = useState<Pt | null>(null);
  /** [2026-11-12] time of the bar hovered on the price chart (tick / minute bars) - a vertical line on the evaluation charts */
  const [priceHovT, setPriceHovT] = useState<number | null>(null);
  // [2026-11-17] axis scales of the buy / sell evaluation charts (nearestPt picks the dot under the cursor with them)
  const buyScales = useRef<Scales | null>(null);
  const sellScales = useRef<Scales | null>(null);
  const grabBuyScales = useMemo(() => scaleGrabber(buyScales), []);
  const grabSellScales = useMemo(() => scaleGrabber(sellScales), []);
  // ---- [2026-12-08] (user 2026-12-08) left panel width (splitter) and the jump chips of the chart scroll area ----
  const [sideW, setSideWRaw] = useState(() => clamp(Number(localStorage.getItem(SIDE_W_KEY)) || SIDE_W_DEFAULT, SIDE_W_MIN, SIDE_W_MAX));
  const setSideW = (w: number) => {
    const v = clamp(Math.round(w), SIDE_W_MIN, SIDE_W_MAX);
    setSideWRaw(v);
    localStorage.setItem(SIDE_W_KEY, String(v));
  };
  const startSideDrag = (e: React.PointerEvent<HTMLDivElement>) => {
    e.preventDefault();
    const x0 = e.clientX;
    const w0 = sideW;
    const move = (ev: PointerEvent) => setSideW(w0 + ev.clientX - x0);
    const up = () => {
      window.removeEventListener('pointermove', move);
      window.removeEventListener('pointerup', up);
      document.body.style.cursor = '';
    };
    document.body.style.cursor = 'col-resize';
    window.addEventListener('pointermove', move);
    window.addEventListener('pointerup', up);
  };
  // [2026-12-13] (user 2026-12-13) top row: one row when the replay controls fit between the notes and the date menu
  const topRow = useRef<HTMLDivElement>(null);
  const [oneRow, setOneRow] = useState(false);
  const fitTopRow = () => {
    const el = topRow.current;
    if (!el) return;
    const w = (sel: string) => (el.querySelector(sel) as HTMLElement | null)?.offsetWidth ?? 0;
    // the notes column stretches: add up its badges instead
    const kids = Array.from(el.querySelector('.tl-top-notes')?.children ?? []) as HTMLElement[];
    const notes = kids.reduce((s, k) => s + k.offsetWidth, 0) + Math.max(0, kids.length - 1) * TOP_GAP;
    const ctl = el.querySelector('.replay-ctl');
    if (!ctl) return setOneRow(false);
    setOneRow((o) => {
      // the controls on one line: their own widths, the slider at its least (less once on one row, so a longer time text or the
      // "r003 로그 없음" note while playing does not flip the layout back and forth)
      const items = Array.from(ctl.children) as HTMLElement[];
      const ctlW = items.reduce(
        (s, k) => s + (k.classList.contains('replay-track') ? (o ? TOP_TRACK_KEEP : TOP_TRACK_MIN) : k.classList.contains('replay-sep') ? TOP_SEP_W : k.offsetWidth),
        Math.max(0, items.length - 1) * TOP_CTL_GAP,
      );
      const need = TOP_PAD + w('.tl-mpick') + (notes ? notes + TOP_GAP : 0) + TOP_GAP + w('.replay-date') + TOP_GAP + ctlW;
      return el.clientWidth >= need;
    });
  };
  useLayoutEffect(fitTopRow);
  useEffect(() => {
    const el = topRow.current;
    if (!el || typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver(() => fitTopRow());
    ro.observe(el);
    return () => ro.disconnect();
  }, []); // eslint-disable-line react-hooks/exhaustive-deps
  const scrollArea = useRef<HTMLDivElement>(null);
  const secBuy = useRef<HTMLElement>(null);
  const secPrice = useRef<HTMLElement>(null);
  const secSell = useRef<HTMLElement>(null);
  const [jumpOn, setJumpOn] = useState<JumpKey>('buy');
  /** scroll offsets of the four charts inside the scroll area (보조지표 = under the price pane of the price chart) */
  const jumpTops = (): [JumpKey, number][] => {
    const box = scrollArea.current;
    if (!box) return [];
    const top = (el: HTMLElement | null) => (el ? el.getBoundingClientRect().top - box.getBoundingClientRect().top + box.scrollTop : 0);
    const priceTop = top(secPrice.current);
    const head = secPrice.current?.querySelector('.price-head') as HTMLElement | null;
    const oscTop = priceTop + (head ? head.offsetHeight + 14 : 30) + (layout.priceH ?? TL_PRICE_H);
    return [
      ['buy', top(secBuy.current)],
      ['price', priceTop],
      ['osc', oscTop],
      ['sell', top(secSell.current)],
    ];
  };
  const jumpTo = (k: JumpKey) => {
    const t = jumpTops().find(([x]) => x === k);
    if (t && scrollArea.current) scrollArea.current.scrollTo({ top: Math.max(0, t[1] - 4), behavior: 'smooth' });
    setJumpOn(k);
  };
  const onChartsScroll = () => {
    const box = scrollArea.current;
    if (!box) return;
    const y = box.scrollTop + 40;
    const atEnd = box.scrollTop + box.clientHeight >= box.scrollHeight - 4;
    let cur: JumpKey = 'buy';
    for (const [k, t] of jumpTops()) if (y >= t) cur = k;
    if (atEnd) cur = 'sell';
    setJumpOn((o) => (o === cur ? o : cur));
  };

  const buyConds = useMemo(() => sortedConds(conditions, 'buy'), [conditions]);
  const sellConds = useMemo(() => sortedConds(conditions, 'sell'), [conditions]);
  const buyHidden = useStore((s) => s.buyHidden);
  const setBuyHidden = useStore((s) => s.setBuyHidden);
  const layout = useStore((s) => s.layout);
  const setLayout = useStore((s) => s.setLayout);
  // ---- [2026-11-27] method tab: the rule strategy (the view as it was) or a side strategy's own records --------------------
  const control = useStore((s) => s.control);
  const methodPick = useStore((s) => s.timelineMethod);
  const setMethodPick = useStore((s) => s.setTimelineMethod);
  const modes = useMemo(() => strategyModes(control), [control]);
  // [2026-12-21] the VRM badge: what the control tab's VRM card says (running bot's live_orders.vrm / running and stored values)
  const vrmMode = vrmBadge(useVrmBoard(control.vrm, botRunningOf(control)));
  const sideEvents = timeline && timeline.code === selected ? timeline.strategy || NO_SIDE : NO_SIDE;
  const ruleTraded = !!timeline && timeline.code === selected && timeline.trades.some((t) => strategyOfTrade(t) === 'rule');
  // [2026-11-30] (user 2026-11-30) which methods have this symbol as a target; 자동 picks among them (the symbol's own method), and a
  // method tab lists only its targets
  // [2026-12-05] (user 2026-12-05: the 12/04 rule list differed from the 12/04 watchlist) a past day / a replay uses the lists the
  // bot traded with THAT day (r016 `targets history`), not today's (composed after the close for the next day). Live today: as before
  // [2026-12-13] (user A plan, Codex 13th re-review) the same reading as the cards / the summary
  const botRunningX = botRunningOf(control);
  const pastDay = !status.live || !!snap?.replay ? snap?.date || status.date || null : null;
  const [dayTargets, setDayTargets] = useState<{ date: string; targets: MethodTargets } | null>(null);
  useEffect(() => {
    if (!pastDay) return;
    let alive = true;
    void window.api
      .targetsHistory(pastDay)
      .then((r) => alive && setDayTargets(r.ok && r.data ? { date: pastDay, targets: parseDayTargets(r.data) } : null))
      .catch(() => alive && setDayTargets(null));
    return () => {
      alive = false;
    };
  }, [pastDay]);
  const usedTargets = pastDay && dayTargets?.date === pastDay ? dayTargets.targets : control.targets;
  const inMethod = useMemo(() => methodMembership(usedTargets, pastDay && dayTargets?.date === pastDay ? false : botRunningX), [usedTargets, pastDay, dayTargets, botRunningX]);
  // [2026-12-28] before r003 starts the day's log names no symbol: the picker lists the targets
  const pending = usePendingSymbols(usedTargets, pastDay && dayTargets?.date === pastDay ? false : botRunningX);
  // the bot's own word wins: its log said "rule 대상 종목 아님" ([TARGET] NOT_RULE_TARGET) for this symbol
  const ruleSaysNo = !!timeline && timeline.code === selected && timeline.events.some((e) => e.reason === 'NOT_RULE_TARGET');
  const members = useMemo(() => TRADE_STRATEGIES.filter((m) => inMethod(m, selected) && !(m === 'rule' && ruleSaysNo)), [inMethod, selected, ruleSaysNo]);
  const autoMethod = useMemo(() => {
    if (!members.length || members.length === TRADE_STRATEGIES.length) return defaultTimelineMethod(modes, sideEvents, ruleTraded);
    const off = { live: false, paper: false };
    const masked = Object.fromEntries(TRADE_STRATEGIES.map((m) => [m, members.includes(m) ? modes[m] : off])) as typeof modes;
    const pick = defaultTimelineMethod(masked, sideEvents.filter((e) => e.strategy !== 'vrm' && members.includes(e.strategy)), ruleTraded && members.includes('rule'));
    return members.includes(pick) ? pick : members[0];
  }, [modes, sideEvents, ruleTraded, members]);
  const method: TradeStrategy = methodPick === 'auto' ? autoMethod : methodPick;
  // [2026-12-20] (user 2026-12-20) the VWAP 회복 모멘텀 tab (r038, paper only) - picked here, not stored with the three methods
  const [vrmPick, setVrmPick] = useState(false);
  const sideKind: SideStrategy | null = vrmPick ? 'vrm' : method === 'rule' ? null : method;
  // (Codex round 1) the name shown for the open tab: the VRM tab is not the auto-picked method
  const methodKo = sideKind ? SIDE_STRATEGY_KO[sideKind] : TRADE_STRATEGY_KO[method];
  const dayX = snap?.date || status.date;
  const tickX = status.live ? snap?.generatedAt : 0;
  const replayX = snap?.replay?.cursor ?? null;
  const [evalRes, setEvalRes] = useState<{ key: string; rows: StrategyEvalRowX[]; total: number } | null>(null);
  const [paperRes, setPaperRes] = useState<{ key: string; rows: PaperTrade[] } | null>(null);
  // [2026-12-25] (user dual-basis-swing-20261225 step 3) the Edge AI tab's basis: 60틱봉 (strategy_eval_edge / edge_only, as before) or
  // 1분봉 (strategy_eval_edge_1m / edge_only_1m) - the same pick as the 가상 매매 tab's
  const [edgeBasis, setEdgeBasisState] = useState<EdgeBasisView>(() => edgeBasisViewOf(localStorage.getItem(EDGE_BASIS_VIEW_KEY)));
  const setEdgeBasis = (b: EdgeBasisView) => {
    localStorage.setItem(EDGE_BASIS_VIEW_KEY, b);
    setEdgeBasisState(b);
  };
  const sideFile: string | null = sideKind === 'edge' ? edgeBookOf(edgeBasis) : sideKind;
  const sideKey = sideKind && selected && dayX ? `${dayX}/${sideFile}/${selected}` : '';
  // [2026-11-30] fix: an answer is kept while the tab still shows the same day / method / symbol (sideKeyRef), not only while the
  // effect that asked is the current one. The trace read waits in the main process' file queue behind the price reads and took
  // longer than one snapshot (2 s in local mode): every answer came after the next snapshot had cancelled it, so the buy-judgement
  // chart stayed empty. One read per key at a time (no pile-up in the queue); a newer answer is never replaced by an older one
  const sideKeyRef = useRef(sideKey);
  sideKeyRef.current = sideKey;
  const evalBusy = useRef('');
  const paperBusy = useRef('');
  useEffect(() => {
    if (!sideKind || !selected || !dayX) return;
    const key = sideKey;
    if (evalBusy.current !== key) {
      evalBusy.current = key;
      void window.api
        .getStrategyEvals(dayX, sideFile || sideKind, selected)
        .then((r) => {
          if (r.ok && sideKeyRef.current === key) setEvalRes({ key, rows: r.rows, total: r.total || 0 });
        })
        .finally(() => {
          if (evalBusy.current === key) evalBusy.current = '';
        });
    }
    const pk = `paper:${sideFile}:${dayX}`;
    const kept = peek<{ day: string; ok: boolean; trades: PaperTrade[] }>(pk);
    if (kept?.ok) setPaperRes((cur) => (cur && cur.key === key ? cur : { key, rows: kept.trades }));
    if (paperBusy.current !== key) {
      paperBusy.current = key;
      void window.api
        .getPaper(dayX, sideFile || sideKind)
        .then((r) => {
          if (r.ok) put(pk, { day: dayX, ...r });
          if (r.ok && sideKeyRef.current === key) setPaperRes({ key, rows: r.trades });
        })
        .finally(() => {
          if (paperBusy.current === key) paperBusy.current = '';
        });
    }
  }, [sideKey, tickX, status.conn]); // eslint-disable-line react-hooks/exhaustive-deps
  const evalRows = evalRes && evalRes.key === sideKey ? evalRes.rows : null;
  const sideTl = useMemo(() => (sideKind ? sideTimeline(sideKind, sideEvents, evalRows || [], replayX) : null), [sideKind, sideEvents, evalRows, replayX]);
  const paperRows = paperRes && paperRes.key === sideKey ? paperRes.rows : null;

  /** every buy row bottom-up: 준비, conditions in evaluation order, 주문 */
  const ruleBuyRows = useMemo(
    () => [
      { key: 'PREP', label: '준비' },
      ...buyConds.map((c) => ({ key: condKeyOf(c.no), label: condKeyOf(c.no) + ' ' + c.title })),   // [2026-12-03] full title (was cut at 10)
      { key: 'ORDER', label: '주문' },
    ],
    [buyConds],
  );
  const buyRows = sideTl ? sideTl.buyRows : ruleBuyRows;
  const buyEvalOnly = useStore((s) => s.buyEvalOnly);
  const setBuyEvalOnly = useStore((s) => s.setBuyEvalOnly);
  const sellHidden = useStore((s) => s.sellHidden);
  const setSellHidden = useStore((s) => s.setSellHidden);
  const sellEvalOnly = useStore((s) => s.sellEvalOnly);
  const setSellEvalOnly = useStore((s) => s.setSellEvalOnly);
  /** every sell row bottom-up: 평가 제외 ('PREP': [HOLD SKIP], e.g. not bought today), conditions, 세션 종료, 주문 */
  const ruleSellRows = useMemo(
    () => [
      { key: 'PREP', label: '평가 제외' },
      ...sellConds.map((c) => ({ key: condKeyOf(c.no), label: condKeyOf(c.no) + ' ' + c.title })),
      { key: 'SESSION_CLOSE', label: '세션 종료' },
      { key: 'ORDER', label: '주문' },
    ],
    [sellConds],
  );
  const sellRows = sideTl ? sideTl.sellRows : ruleSellRows;

  // [2026-11-18] a KRX-only symbol: only what falls in the KRX session (09:00 - 15:30) is drawn
  // [2026-11-19] ... 09:00 - 20:00 (KRX after-hours market); NXT = the day's WATCH line or the server's flag on the price answer
  // (holdings outside the watchlist have no WATCH line)
  // [2026-11-20] 운용 시간 = 정규장만: every symbol 09:00 - 15:30
  // [2026-11-23] ... but on the live day the hours traded right now stay (shownSessionRange): at 08:43 the pre-market bars were
  // all filtered out and the chart said there were no bars
  const shownNow = status.live && !snap?.replay ? Date.now() : null;
  const day = snap?.date || status.date;
  const dayRange = useMemo(() => kstDayRange(day), [day]);
  const selNxt = !!snap?.symbols.find((s) => s.code === selected)?.nxt || (price?.ok === true && price.nxt === true);
  const krxRange = selNxt && nxtOn ? null : shownSessionRange(day, nxtOn ? false : selNxt, nxtOn, shownNow);
  const inDay = (t: number) => !dayRange || (t >= dayRange[0] && t < dayRange[1]);
  const inShown = (t: number) => inDay(t) && (!krxRange || (t >= krxRange[0] && t <= krxRange[1]));
  const allEvents = sideTl ? sideTl.events : timeline && timeline.code === selected ? timeline.events : NO_EVENTS;
  const events = useMemo(() => allEvents.filter((e) => inShown(e.ts)), [allEvents, dayRange, krxRange?.[0], krxRange?.[1]]); // eslint-disable-line react-hooks/exhaustive-deps
  // [2026-11-30] "제세금 포함" (the switch of 보유 현황 / 매매 결과): real sells net of the estimated costs, paper closes before costs when off
  const net = useStore((s) => s.feesIncluded);
  const allTrades = useMemo(() => netTrades(timeline && timeline.code === selected ? timeline.trades : NO_TRADES, net), [timeline, selected, net]);
  // a side tab: that method's real fills + its paper trades of the symbol
  const trades = useMemo(
    () =>
      sideKind
        ? [...allTrades.filter((t) => strategyOfTrade(t) === sideKind), ...paperTradesAsTrades(paperTradesFor(paperRows || [], net), selected || '', sideKind, replayX)].sort((a, b) => a.ts - b.ts)
        : allTrades.filter((t) => strategyOfTrade(t) === 'rule'), // each tab shows its own method's fills (the side fills are on their tabs)
    [allTrades, sideKind, paperRows, selected, replayX, net],
  );
  // Carried positions retain their original buy in the details, but an older fill cannot extend the daily chart.
  const dayTrades = useMemo(() => trades.filter((t) => inDay(t.ts)), [trades, dayRange]); // eslint-disable-line react-hooks/exhaustive-deps
  const buyKeysWithEvents = useMemo(() => new Set(events.filter((e) => e.side === 'buy').map((e) => e.condKey)), [events]);
  // sell rows with evaluations of this symbol: sell events + the condition of each sell fill
  const sellKeysWithEvents = useMemo(
    () => new Set([...events.filter((e) => e.side === 'sell').map((e) => e.condKey), ...trades.filter((t) => t.side === 'SELL' && t.condKey).map((t) => t.condKey as string)]),
    [events, trades],
  );
  const timelineReady = !!timeline && timeline.code === selected;
  // [2026-12-01] (user 2026-12-01) the Edge AI / VWAP tabs have the same "y축 항목" picker - their own picks per method (sidePick),
  // their rows are the method's stages, not the rule conditions; ready = the method's trace for this symbol has arrived
  const sidePick = useStore((s) => s.sidePick);
  const setSidePick = useStore((s) => s.setSidePick);
  const sp = sideKind ? sidePick[sideKind] : null;
  const pick = {
    buyHidden: sp ? sp.buyHidden : buyHidden,
    setBuyHidden: sideKind ? (k: string[]) => setSidePick(sideKind, { buyHidden: k }) : setBuyHidden,
    buyEvalOnly: sp ? sp.buyEvalOnly : buyEvalOnly,
    setBuyEvalOnly: sideKind ? (on: boolean) => setSidePick(sideKind, { buyEvalOnly: on }) : setBuyEvalOnly,
    sellHidden: sp ? sp.sellHidden : sellHidden,
    setSellHidden: sideKind ? (k: string[]) => setSidePick(sideKind, { sellHidden: k }) : setSellHidden,
    sellEvalOnly: sp ? sp.sellEvalOnly : sellEvalOnly,
    setSellEvalOnly: sideKind ? (on: boolean) => setSidePick(sideKind, { sellEvalOnly: on }) : setSellEvalOnly,
  };
  const rowsReady = sideKind ? timelineReady && evalRows !== null : timelineReady;
  const rowScope = sideKind || 'rule';
  const { hiddenKeys, shownRows, loading: buyRowsLoading } = useRowPick(buyRows, pick.buyHidden, pick.buyEvalOnly, buyKeysWithEvents, rowsReady, rowScope);
  const { hiddenKeys: sellHiddenKeys, shownRows: shownSellRows, loading: sellRowsLoading } = useRowPick(sellRows, pick.sellHidden, pick.sellEvalOnly, sellKeysWithEvents, rowsReady, rowScope);
  const buyY = useMemo(() => new Map(shownRows.map((r, i) => [r.key, i])), [shownRows]);
  const sellY = useMemo(() => new Map(shownSellRows.map((r, i) => [r.key, i])), [shownSellRows]);
  const buyPts = useMemo(() => events.filter((e) => e.side === 'buy' && buyY.has(e.condKey)).map((ev) => ({ x: ev.ts, y: buyY.get(ev.condKey)!, ev })), [events, buyY]);
  const sellPts = useMemo(() => events.filter((e) => e.side === 'sell' && sellY.has(e.condKey)).map((ev) => ({ x: ev.ts, y: sellY.get(ev.condKey)!, ev })), [events, sellY]);
  // per-series arrays kept stable: the charts re-render with every hovered bar of the price chart
  const buySeries = useMemo(() => SERIES.map((sr) => ({ ...sr, data: buyPts.filter((p) => p.ev.result === sr.key) })), [buyPts]);
  const sellSeries = useMemo(
    () => ({ pass: sellPts.filter((p) => p.ev.result === 'pass'), hold: sellPts.filter((p) => p.ev.result === 'hold'), info: sellPts.filter((p) => p.ev.result === 'info') }),
    [sellPts],
  );
  /** [2026-11-17] the sell dots actually drawn (the three series above) - what the cursor can pick */
  const sellShownPts = useMemo(() => [...sellSeries.pass, ...sellSeries.hold, ...sellSeries.info], [sellSeries]);
  // a pinned dot belongs to one symbol's events: another symbol (or a reloaded day) releases it
  useEffect(() => {
    setPinBuy(null);
    setPinSell(null);
    setPriceHovT(null);
  }, [selected, snap?.date]);
  const replayAt = snap?.replay?.cursor ?? null;
  // tick / minute bars of the day widen the axis too (evaluations may stop before the close, e.g. r003 stopped at 13:40)
  const intradayKind = chart.kind === 'tick' || chart.kind === 'min';
  const keptBars = useMemo(() => (price?.ok ? (intradayKind ? price.bars.filter((b) => inShown(b.t)) : price.bars) : []), [price, dayRange, krxRange?.[0], krxRange?.[1], intradayKind]); // eslint-disable-line react-hooks/exhaustive-deps
  const barTs = intradayKind && keptBars.length ? [keptBars[0].t, keptBars[keptBars.length - 1].t2 ?? keptBars[keptBars.length - 1].t] : [];
  const xs = [...events.map((e) => e.ts), ...dayTrades.map((t) => t.ts), ...barTs].filter(Number.isFinite);
  // [2026-11-16] the axis spans the day's whole trading session from the start, so the charts fill in from the left at the final
  // scale instead of stretching the first minutes over the whole width; events or bars outside it widen it.
  // [2026-11-18] the same 08:00 - 20:00 frame for every symbol (KRX-only too) - the x axis does not move between symbols
  const session = shownSessionRange(day, true, nxtOn, shownNow);
  const full: [number, number] = session
    ? [Math.min(session[0], ...xs), Math.max(session[1], ...xs)]
    : xs.length
      ? [Math.min(...xs), replayAt !== null ? Math.max(replayAt, Math.min(...xs) + 60000) : Math.max(...xs)]
      : replayAt !== null
        ? [replayAt - 30 * 60000, replayAt]
        : [0, 1];
  // visible window: whole range or a span moved with the slider (both charts follow it)
  const [span, setSpan] = useState(0);
  const [startPct, setStartPct] = useState(100);
  const fullLen = full[1] - full[0];
  const win = span > 0 && span < fullLen ? span : 0;
  const winStart = win ? full[0] + ((fullLen - win) * startPct) / 100 : full[0];
  /** [2026-11-12] span picked on the price chart (wheel / drag selection); null = the range chosen above */
  const [zoom, setZoom] = useState<[number, number] | null>(null);
  useEffect(() => setZoom(null), [selected, snap?.date, span, chart.kind]);
  // [2026-12-05] any bar kind (the 축소 / 확대 buttons and the scroll bar set it too; day bars ignore the evaluation time axis)
  const zoomOk = zoom && zoom[1] > zoom[0] && zoom[0] < full[1] && zoom[1] > full[0];
  const domain: [number, number] = zoomOk ? zoom : win ? [winStart, winStart + win] : full;
  /** [2026-12-05] 축소 (f > 1) / 확대 (f < 1) around the middle of the shown span; back to the whole day when it reaches it */
  const zoomBy = (f: number) => {
    const len = Math.max(5 * 60000, Math.min(fullLen, (domain[1] - domain[0]) * f));
    if (len >= fullLen - 1000) {
      setZoom(null);
      setSpan(0);
      return;
    }
    // [2026-12-07] zooming in: around the middle of the data inside the shown span (bars / evaluations / fills), not the middle of
    // the empty rest of the day
    const inDom = xs.filter((x) => x >= domain[0] && x <= domain[1]);
    const mid = f < 1 && inDom.length ? (Math.min(...inDom) + Math.max(...inDom)) / 2 : (domain[0] + domain[1]) / 2;
    const a = Math.max(full[0], Math.min(mid - len / 2, full[1] - len));
    setZoom([a, a + len]);
  };
  // [2026-12-05] the scroll bar under 보기 범위: its thumb is the shown span within the whole day
  const scrollBox = useRef<HTMLDivElement>(null);
  const scrollSync = useRef(false);
  const domLen = domain[1] - domain[0];
  const zoomed = fullLen > 0 && domLen < fullLen - 1000;
  useLayoutEffect(() => {
    const el = scrollBox.current;
    if (!el || !zoomed) return;
    const target = ((domain[0] - full[0]) / fullLen) * el.scrollWidth;
    if (Math.abs(el.scrollLeft - target) > 1) {
      scrollSync.current = true;
      el.scrollLeft = target;
    }
  }, [domain[0], domain[1], full[0], full[1], zoomed]); // eslint-disable-line react-hooks/exhaustive-deps
  const onScrollBar = (el: HTMLDivElement) => {
    if (scrollSync.current) {
      scrollSync.current = false;
      return;
    }
    const a = full[0] + (el.scrollLeft / el.scrollWidth) * fullLen;
    setZoom([a, Math.min(full[1], a + domLen)]);
  };
  // explicit ticks (recharts' automatic ticks on a time scale bunch up at the start); the step follows the visible span
  const xTicks = useMemo(() => {
    const len = (domain[1] - domain[0]) / 60000;
    const step = (len > 180 ? 30 : len > 90 ? 15 : len > 40 ? 10 : len > 15 ? 5 : len > 6 ? 2 : 1) * 60 * 1000;
    const out: number[] = [];
    for (let t = Math.ceil(domain[0] / step) * step; t <= domain[1]; t += step) out.push(t);
    return out;
  }, [domain[0], domain[1]]);
  const sym = snap?.symbols.find((s) => s.code === selected);

  // price bars: on symbol/day/chart change, and with every snapshot while the day is live
  const chartN = chart.kind === 'tick' ? chart.tickN : chart.minN;
  const liveTick = status.live ? snap?.generatedAt : 0;
  const warmup = chart.ind.length > 0 && (chart.kind === 'tick' || chart.kind === 'min');
  const reqKey = `${day}/${selected}/${chart.kind}/${chartN}/${warmup ? 'w' : ''}${sym?.nxt ? 'x' : ''}`;
  // [2026-11-19] request + dataCache key shared with the background fetch (prefetch.ts)
  const fx = selected && day ? timelinePriceFetch(day, selected, chart, !!sym?.nxt) : null;
  const lastKey = useRef('');
  const [fillTick, setFillTick] = useState(0);
  // [2026-12-29] today's missed ranges are being filled from KIS: ask again (the day may be stopped, so no snapshot does)
  useEffect(() => {
    const ms = fillPollMs(price?.fill);
    if (ms === null) return;
    const t = setTimeout(() => setFillTick((n) => n + 1), ms);
    return () => clearTimeout(t);
  }, [price]);
  useEffect(() => {
    if (!selected || !day || !fx) return setPrice(null);
    const seq = ++reqSeq.current;
    const changed = lastKey.current !== reqKey;
    lastKey.current = reqKey;
    const ck = fx.key;
    if (changed) {
      // [2026-11-18] seen before: draw the kept bars now, refresh below
      const kept = peek<PriceResponse>(ck);
      setPrice(kept || null);
      setPriceLoading(!kept);
    }
    // [2026-12-03] fix (user 2026-12-03: the price chart stayed at "불러오는 중"): a rejected call or one with no answer within
    // PRICE_WAIT_MS ends the loading state with an error line - the next refresh (live) or a symbol switch asks again
    let answered = false;
    const finish = (r: PriceResponse) => {
      answered = true;
      if (r.ok) put(ck, r);
      if (seq !== reqSeq.current) {
        // [2026-12-05] a newer run of the same chart (method / connection change) may never answer - this answer draws
        if (r.ok && lastKey.current === reqKey) {
          setPrice(r);
          setPriceLoading(false);
        }
        return;
      }
      setPriceLoading(false);
      // a failed live refresh keeps the bars already shown (also the kept bars of a switch)
      if (r.ok || ((changed || r.filling) && !peek(ck))) setPrice(r);
    };
    // the late answer still draws (finish above); the wait only ends the loading line when nothing is shown
    const timer = setTimeout(() => {
      if (answered || seq !== reqSeq.current) return;
      setPriceLoading(false);
      // [2026-12-05] an earlier run of the same chart answered meanwhile: draw it instead of waiting on
      const kept = peek<PriceResponse>(ck);
      if (kept) return setPrice(kept);
      setPrice({ ok: false, bars: [], error: `주가 응답이 ${PRICE_WAIT_MS / 1000}초 넘게 없습니다 - 응답이 오면 바로 그리고, 다음 갱신 때도 다시 요청합니다` });
    }, PRICE_WAIT_MS);
    void window.api
      .getPrice({ ...fx.req, fill: true })
      .then(finish, (e) => finish({ ok: false, bars: [], error: `주가 요청 실패: ${String((e as Error)?.message || e).split('\n')[0]}` }))
      .finally(() => clearTimeout(timer));
  }, [reqKey, liveTick, status.conn, method, fillTick]); // eslint-disable-line react-hooks/exhaustive-deps

  // past-day replay: intraday bars after the replay time are not shown yet
  const shownBars = useMemo(
    () => (price?.ok ? barsUpTo(keptBars, replayAt, chart.kind === 'tick' || chart.kind === 'min') : []),
    [price, keptBars, replayAt, chart.kind],
  );
  // memoized so hovering the price chart does not rebuild its paths
  const intradayDomain = useMemo<[number, number] | null>(() => (xs.length || session ? [domain[0], domain[1]] : null), [xs.length > 0 || !!session, domain[0], domain[1]]); // eslint-disable-line react-hooks/exhaustive-deps
  const buyLabel = (v: number) => shownRows[v]?.label || '';
  // heights: dragged by the user (layout) or the defaults
  // [2026-12-01] (user 2026-12-01) the evaluation charts follow the rows shown (y축 항목 / tab / 이 종목 평가된 항목만): a drag sets the
  // height of one row (layout.buyRowH / sellRowH), not a fixed height - fewer rows, a lower chart
  const buyN = Math.max(1, shownRows.length);
  const sellN = Math.max(1, shownSellRows.length);
  const buyH = layout.buyRowH
    ? clamp(BUY_BASE_H + buyN * layout.buyRowH, GRIP_MIN, GRIP_MAX)
    : Math.max(GRIP_MIN, Math.min(520, BUY_BASE_H + buyN * BUY_ROW_H));
  const sellH = layout.sellRowH
    ? clamp(SELL_BASE_H + sellN * layout.sellRowH, GRIP_MIN, GRIP_MAX)
    : Math.max(160, Math.min(SELL_DEFAULT_H, SELL_BASE_H + sellN * SELL_ROW_H));
  const rowHOf = (h: number, base: number, n: number) => clamp((h - base) / n, ROW_H_MIN, ROW_H_MAX);
  const priceBoxH = chartHeight(chart.ind, TL_OSC_H, layout.priceH ?? TL_PRICE_H, layout.osc);
  const sellLabel = (v: number) => shownSellRows[v]?.label || '';
  // [2026-12-03] one y-axis width for both evaluation charts (and the price chart's left edge): the longest label shown
  const axisW = yAxisWidth([...shownRows, ...shownSellRows].map((r) => r.label));

  // [2026-11-30] fix (user 2026-11-30): the fill labels were recharts line labels and ran over each other when fills were minutes
  // apart - the lines stay, their labels are laid out in lanes by markerLabels (Customized) so none overlaps another
  const markers = dayTrades.map((t, i) => (
    <ReferenceLine key={i} x={t.ts} stroke={fillColor(t)} strokeDasharray={t.paper ? '1 4' : '4 3'} />
  ));
  const markerLabelsEl = useMemo(() => markerLabels(dayTrades), [dayTrades]);

  // [2026-11-28, Codex review] the head line counts what is shown: the tab's method, real and paper apart (the symbol's total
  // realized figure mixed every method into each tab)
  /** [2026-12-08] one crosshair for the four charts: the bar hovered on the price chart, else the dot hovered on an evaluation chart */
  const crossT = priceHovT ?? hovBuy?.x ?? hovSell?.x ?? null;
  const realN = trades.filter((t) => !t.paper).length;
  const paperN = trades.length - realN;
  const realSells = trades.filter((t) => !t.paper && t.side === 'SELL' && Number.isFinite(t.pnlKrw as number));
  const realSold = realSells.length > 0;
  const realPnl = realSells.reduce((a2, t) => a2 + (t.pnlKrw as number), 0);
  // ---- [2026-11-30] (user 2026-11-30) 매도 평가 follows the method shown: whose holding it is, the method's holding line, tp / sl
  // [2026-12-30] the account's shares of the symbol (live day): undefined = not known (the bot's log alone), null = none held. The bot's
  // hold check stays only while the account still holds the symbol
  const acctRow = replayX === null ? accountRow(snap, selected) : undefined;
  const acct = replayX === null ? snap?.account : undefined;
  const sideHold = useMemo(() => fitHolding(sideTl?.holding, acct), [sideTl?.holding, acct]);
  const holder = useMemo(() => {
    const h = sellHolder(!!sym?.position && sym.position.qty > 0, allTrades, sideEvents);
    return acctRow === null && !sym?.position ? { ...h, real: null } : h;
  }, [sym?.position, allTrades, sideEvents, acctRow]);
  const lastPx = shownBars.length ? shownBars[shownBars.length - 1].c : undefined;
  /** the open paper trade of this symbol on the side tab (paperRows are the tab's method) */
  const paperOpen = sideKind ? (paperRows || []).filter((t) => t.code === selected && t.exitTs === undefined && (replayX === null || t.entryTs <= replayX)).pop() : undefined;
  const sellLevels = useMemo(() => {
    const out: { price: number; label: string; kind: 'tp' | 'sl' }[] = [];
    if (!sideKind) return out;
    const h = sideHold;
    if (h) {
      const lv = holdLevels(h);
      if (lv.tp) out.push({ price: lv.tp, label: `${SIDE_STRATEGY_KO[sideKind]} 익절`, kind: 'tp' });
      if (lv.sl) out.push({ price: lv.sl, label: `${SIDE_STRATEGY_KO[sideKind]} 손절`, kind: 'sl' });
    } else if (paperOpen) {
      if (paperOpen.tpPx) out.push({ price: paperOpen.tpPx, label: '가상 익절', kind: 'tp' });
      if (paperOpen.slPx) out.push({ price: paperOpen.slPx, label: '가상 손절', kind: 'sl' });
    }
    return out;
  }, [sideKind, sideHold, paperOpen?.tpPx, paperOpen?.slPx]); // eslint-disable-line react-hooks/exhaustive-deps
  const otherHolder = holder.real && holder.real !== method ? holder.real : null;
  const holdLine = (() => {
    const pct = (v: number | undefined) => (v === undefined ? '-' : `${v > 0 ? '+' : ''}${v.toFixed(2)}%`);
    const cls = (v: number | undefined) => (v === undefined || v === 0 ? '' : v > 0 ? 'gain' : 'loss');
    if (!sideKind) {
      const p = sym?.position;
      if (!p || !(p.qty > 0) || holder.real !== 'rule') return null;
      const k = lastPx ? feePnlKrw(p.buyPrice, lastPx, p.qty, net) : undefined;
      const r = lastPx ? feePnlPct(p.buyPrice, lastPx, p.qty, net) : undefined;
      return (
        <span className="tl-sell-pos" title={`규칙 매매 보유분 - 최근 봉 종가 기준 평가${net ? ' (제세금 포함: 지금 판다고 본 비용 차감)' : ''}`}>
          보유 {fmtInt(p.qty)}주 · 평단 {fmtInt(p.buyPrice)}
          {lastPx && (
            <>
              {' '}· 평가 <b className={cls(r)}>{fmtKrw(k)} ({pct(r)})</b>
            </>
          )}
          {p.buyTs ? ` · 보유 ${Math.max(0, Math.round(((replayX ?? Date.now()) - p.buyTs) / 60000))}분` : ''}
        </span>
      );
    }
    const h = sideHold;
    if (h)
      return (
        <span className="tl-sell-pos" title={h.raw}>
          {h.mode === 'paper' ? '가상 ' : ''}보유 {h.qty ?? '-'}주 · 원가 {fmtInt(h.avg)} · 손익 <b className={cls(h.pnlPct)}>{pct(h.pnlPct)}</b>
          {/* [2026-12-09] (user 2026-12-09) the level gaps and the check time on one line */}
          <span>
            {levelGapKo(h.pnlPct, h.tpPct, h.slPct) ? `${levelGapKo(h.pnlPct, h.tpPct, h.slPct)} ` : ''}
            <span className="muted">({fmtKstTime(h.ts).slice(0, 5)} 봇 점검)</span>
          </span>
        </span>
      );
    if (paperOpen) {
      const r = lastPx ? (net ? feePnlPct(paperOpen.entry, lastPx, 1, true) : (lastPx / paperOpen.entry - 1) * 100) : undefined;
      const tpG = paperOpen.tpPx && lastPx ? ((paperOpen.tpPx - lastPx) / lastPx) * 100 : undefined;
      const slG = paperOpen.slPx && lastPx ? ((lastPx - paperOpen.slPx) / lastPx) * 100 : undefined;
      return (
        <span className="tl-sell-pos" title="가상 매매 보유 - 최근 봉 종가 기준">
          가상 보유 · 진입 {fmtInt(paperOpen.entry)} ({fmtKstTime(paperOpen.entryTs).slice(0, 5)}) · 평가 <b className={cls(r)}>{pct(r)}</b>
          {(tpG !== undefined || slG !== undefined) && (
            <span>
              {tpG !== undefined ? `익절 ${fmtInt(paperOpen.tpPx)}까지 ${Math.max(0, tpG).toFixed(2)}%` : ''}
              {tpG !== undefined && slG !== undefined ? ' · ' : ''}
              {slG !== undefined ? `손절 ${fmtInt(paperOpen.slPx)}까지 ${Math.max(0, slG).toFixed(2)}%` : ''}
            </span>
          )}
        </span>
      );
    }
    return null;
  })();
  /** [2026-12-30] the account's holding as the 잔고 window shows it, on every method tab (also shares bought by hand) */
  const acctLine = (() => {
    if (!acctRow || !acct) return null;
    const k = lastPx ? feePnlKrw(acctRow.avg, lastPx, acctRow.qty, net) : undefined;
    const r = lastPx ? feePnlPct(acctRow.avg, lastPx, acctRow.qty, net) : undefined;
    return (
      <span className="tl-sell-pos" title={`계좌 잔고 (${acct.src === 'kis' ? 'KIS 잔고 조회' : '봇의 계좌 동기화'} ${fmtKstTime(acct.at)}) - 직접 매수분 포함, 최근 봉 종가 기준 평가${net ? ' (제세금 포함)' : ''}`}>
        계좌 보유 {fmtInt(acctRow.qty)}주 · 평단 {fmtInt(acctRow.avg)}
        {lastPx && (
          <>
            {' '}· 평가 <b className={r ? (r > 0 ? 'gain' : 'loss') : ''}>{fmtKrw(k)} ({r === undefined ? '-' : `${r > 0 ? '+' : ''}${r.toFixed(2)}%`})</b>
          </>
        )}
      </span>
    );
  })();
  const sellHead = (
    <>
      {acctLine}
      {/* the rule tab's line would say the same holding twice */}
      {acctLine && !sideKind ? null : holdLine}
    </>
  );
  // [2026-11-30] (user 2026-11-30 "매수 평가 칸도 같은 방식으로 보유 요약") the buy panel's head: the method's buys of the symbol today
  // (real / paper, the last one against the last bar), how far the rule conditions got, and the same holding line as 매도 평가
  const buyHead = (() => {
    const buys = trades.filter((t) => t.side === 'BUY');
    const realB = buys.filter((t) => !t.paper);
    const paperB = buys.length - realB.length;
    const last = buys[buys.length - 1];
    const gap = last && lastPx && last.price > 0 ? (lastPx / last.price - 1) * 100 : undefined;
    const depth = !sideKind && sym && buyConds.length ? sym.furthestOrderToday : undefined;
    return (
      <span className="tl-sell-pos" title={`${methodKo} - 오늘 이 종목의 매수 (실제 체결${sideKind ? ' / 가상 매매' : ''})와 보유. 최근가 = 주가 차트의 마지막 봉`}>
        <span>
          오늘 매수 {realB.length}건{paperB ? ` · 가상 ${paperB}건` : ''}
          {last && (
            <>
            {' '}· 마지막 {fmtKstTime(last.ts).slice(0, 5)} {last.paper ? '가상 ' : ''}
            {Number.isFinite(last.price) ? `${last.approx ? '≈' : ''}${fmtInt(last.price)}` : ''}
            {gap !== undefined && (
              <>
                {' '}· 최근가 대비 <b className={gap > 0 ? 'gain' : gap < 0 ? 'loss' : ''}>{`${gap > 0 ? '+' : ''}${gap.toFixed(2)}%`}</b>
              </>
            )}
            </>
          )}
        </span>
        {depth !== undefined && (
          <span title="오늘 통과한 매수 조건 중 가장 깊은 순번 (조건 평가 순서, 전부 통과 = 주문 조건 충족)">
            최고 도달 {depth < 0 ? '없음' : depth >= buyConds.length ? `전 조건 통과 (${buyConds.length})` : `${depth + 1}/${buyConds.length}`}
          </span>
        )}
        {acctLine}
        {acctLine && !sideKind ? null : holdLine}
      </span>
    );
  })();
  // [2026-11-27] status line of a side tab: what the bot last said (never worked out here)
  /** [2026-12-07] the rule trade's regular-session new-buy close time from the bot's [TARGET] line (RULE_BUY_CLOSED HH:MM), null = none */
  const ruleClosedAt = useMemo(() => {
    const e = events.find((x) => typeof x.reason === 'string' && x.reason.startsWith('RULE_BUY_CLOSED '));
    return e ? (e.reason as string).slice('RULE_BUY_CLOSED '.length) : null;
  }, [events]);
  /** [2026-12-07] (user 2026-12-07) a side tab: the method's new-buy close time once the bot said it today (kept after the 11-minute note) */
  // [2026-12-13] (Codex 6th re-review) the live day: the running r003's lines only - an earlier run's close / block is not this run's
  const runLines = runNotes(snap?.strategyNotes, status.live ? runStartMs(control.status) : 0);
  const sideClosedAt = sideKind ? entryClosedAt(runLines, sideKind) : null;
  const blockNote = (() => {
    if (!sideKind) return null;
    const notes = runLines.filter((n) => n.strategy === sideKind && n.mode === 'live');
    const last = notes[notes.length - 1];
    const ref = snap?.lastLineTs || 0;
    return last && last.kind === 'blocked' && ref - last.lastTs <= BLOCK_NOTE_FRESH_MS ? last : null;
  })();
  // [2026-11-30] a method tab: the symbol list / auto view walk only that method's targets (자동 = every symbol)
  // [2026-12-21] (user: 자동 = 4개 매매 방식의 대상 종목, 각 방식 = 그 방식에 적용 중인 대상 종목) VRM lists its own targets (was every
  // symbol); 자동 lists the union of the four methods' targets + the symbols held (their sells are judged) - was every watched symbol,
  // the reserves included. A method without a list (= its whole scope) or not known lets every symbol through, as before
  const held = useMemo(() => new Set([...(snap?.symbols || []).filter((s) => s.position).map((s) => s.code), ...Object.keys(snap?.account?.rows || {})]), [snap?.symbols, snap?.account]);
  // only a VRM list counts under 자동 (an empty VRM list = VRM buys nothing; a list not known lets every symbol through)
  const vrmListed = targetsInUse(usedTargets?.vrm, pastDay && dayTargets?.date === pastDay ? false : botRunningX).list.length > 0;
  const methodOnly = useMemo(
    () =>
      vrmPick
        ? (code: string) => inMethod('vrm', code)
        : methodPick === 'auto'
          ? (code: string) => held.has(code) || (vrmListed && inMethod('vrm', code)) || TRADE_STRATEGIES.some((m) => inMethod(m, code))
          : (code: string) => inMethod(methodPick, code),
    [methodPick, inMethod, vrmPick, held, vrmListed],
  );
  const methodSeg = (
    <div className="tl-mpick">
      {/* [2026-12-04] (user 2026-12-04, design A안) one colour per method: a dot + name + 실제 / 가상 badge; the picked tab (or, under 자동,
          the method it chose) is tinted with that colour. [2026-12-08] what 자동 chose / the last judgement moved to the left panel */}
      <div className="tl-mseg" title="타임라인에 보일 매매 방식. 자동 = 이 종목을 보유 / 주문한 방식, 없으면 실제 주문 중인 방식, 그다음 가상 매매 중인 방식">
        <button type="button" className={`tl-mauto ${methodPick === 'auto' && !vrmPick ? 'on' : ''}`} onClick={() => (setVrmPick(false), setMethodPick('auto'))} title={methodPick === 'auto' ? `자동 선택: ${TRADE_STRATEGY_KO[method]}` : undefined}>
          <svg viewBox="0 0 24 24" width="14" height="14" aria-hidden="true">
            <path d="M13 2 4 14h7l-1 8 9-12h-7z" fill="none" stroke="currentColor" strokeWidth="2" strokeLinejoin="round" />
          </svg>
          자동
        </button>
        {TRADE_STRATEGIES.map((m) => {
          const mode = modes[m].live ? 'live' : modes[m].paper ? 'paper' : 'off';
          const pick = !vrmPick && (methodPick === m || (methodPick === 'auto' && method === m));
          const out = methodPick === 'auto' && !members.includes(m);
          return (
            <button
              key={m}
              type="button"
              className={`tl-m m-${m} ${pick ? 'pick' : ''} ${out ? 'out' : ''}`}
              title={methodPick === 'auto' ? (members.includes(m) ? `이 종목은 ${TRADE_STRATEGY_KO[m]} 대상 종목입니다` : `${TRADE_STRATEGY_KO[m]} 대상 종목이 아닙니다`) : undefined}
              onClick={() => (setVrmPick(false), setMethodPick(m))}
            >
              <i className="tl-dot" />
              {TRADE_STRATEGY_KO[m]}
              {status.live && <i className={`tl-mode ${mode}`}>{strategyModeKo(modes[m]).replace(' 매매', '')}</i>}
            </button>
          );
        })}
        {sideKind === 'edge' && (
          <span className="seg tl-edge-basis" title="Edge AI 기록의 봉 기준 (제어 탭 Edge AI 카드 봉 기준 - 둘 다 켜면 기록 2개)">
            {(['60t', '1m'] as EdgeBasisView[]).map((b) => (
              <button key={b} type="button" className={edgeBasis === b ? 'on' : ''} onClick={() => setEdgeBasis(b)}>
                {EDGE_BASIS_VIEW_KO[b]}
              </button>
            ))}
          </span>
        )}
        {/* [2026-12-20] VWAP 회복 모멘텀 (r038): paper only, judges every watched symbol (r001 VRM_ENABLED) */}
        <button
          type="button"
          className={`tl-m m-vrm ${vrmPick ? 'pick' : ''}`}
          title="VRM 매매 (가상 / 실전): 감시목록 전체의 1분봉 판정 기록. 실패한 필수 조건 이름은 매수 판정 점 / 왼쪽 판정 칸에 나옵니다. 실전(VRM_MODE live)이면 매수 신호는 실제 주문으로 넘어가고 체결은 VWAP 실전 장부에 기록됩니다 (사유 VRM). 꺼져 있으면(VRM_ENABLED false) 기록이 없습니다"
          onClick={() => setVrmPick(true)}
        >
          <i className="tl-dot" />
          {SIDE_STRATEGY_KO.vrm}
          {/* [2026-12-21] (user: 제어 창은 실전인데 여기는 가상) the same state as the control tab's VRM card (was always 가상) */}
          {status.live && (
            <i className={`tl-mode ${vrmMode[1]}`} title={vrmMode[2]}>
              {vrmMode[0]}
            </i>
          )}
        </button>
      </div>
    </div>
  );
  // [2026-12-08] (user 2026-12-08) the trading-rule notes: one short line each in the top row (the whole text in the tooltip)
  const topBadges = (
    <>
      {/* [2026-11-30] a backup symbol of the watchlist (r003 [WL SPLIT] backup_codes): not polled, so no method judges it */}
      {sym?.watch === 'backup' && (
        <span className="badge-warn" title="r003 은 감시목록 중 동시 감시 수(ACTIVE_WATCHLIST_SIZE)만큼만 순회하고 나머지는 대기열에 둡니다. 대기열 종목은 시세 · 매수 판정을 하지 않으며, 활성 종목이 탈락 / 졸업하면 순서대로 올라옵니다 ([ACT PROMOTE]). 봇이 순회하지 않아 어느 매매 방식도 판정하지 않습니다">
          감시 대기열 종목 - 판정 안 함
        </span>
      )}
      {/* [2026-11-30] the rule trade does not evaluate this symbol's buy conditions (r003 [TARGET] line): only [CHECK] dots follow */}
      {!sideKind && events.some((e) => e.reason === 'NOT_RULE_TARGET') && (
        <span className="badge-warn" title="봇 로그 [TARGET] 'rule 대상 종목 아님 - 신규 매수 평가 안 함'. 신규 매수 조건을 평가하지 않아 준비 줄만 표시됩니다. 매매 방식별 대상 종목은 대상 구성에서 정합니다. 이 종목은 다른 방식(Edge AI / VWAP) 탭에서 판정을 볼 수 있습니다">
          규칙 매매 대상 아님 - 매수 조건 평가 안 함
        </span>
      )}
      {/* [2026-12-07] (user 2026-12-07) the rule trade's regular-session new-buy close passed (r003 [TARGET] line, RULE_BUY_CLOSED) */}
      {!sideKind && ruleClosedAt && (
        <span className="badge-warn" title="봇 로그 [TARGET] '정규장 신규 매수 마감 이후 - 신규 매수 평가 안 함'. 설정 RULE_REGULAR_NO_BUY_AFTER (규칙 매매 정규장 신규 매수 마감 시각, 빈 값 = 끔). 이후로는 매수 조건을 평가하지 않아 준비 줄만 표시됩니다. VWAP / Edge AI 매매, 매도 / 청산, NXT 세션은 영향 없음">
          규칙 매수 마감 {ruleClosedAt} 이후 - 준비 줄만
        </span>
      )}
      {sideKind && sideClosedAt && !(blockNote && /ENTRY_WINDOW_CLOSED_/.test(blockNote.text)) && (
        <span className="tl-rule-note" title="봇 로그 '신규 매수 중단 | ENTRY_WINDOW_CLOSED_HH:MM' (정규장 동안 10분마다 기록). 이 시각 이후로는 이 매매 방식이 신규 매수를 판정하지 않아 매수 판정 점이 없습니다. 보유 종목의 청산은 계속합니다">
          신규 매수 마감 {sideClosedAt} 이후 · 청산만
        </span>
      )}
      {sideKind && sideTl && blockNote && (
        <span
          className="badge-warn"
          title={`봇 로그 그대로: "신규 매수 중단 | ${blockNote.text}" - 처음 ${fmtKstTime(blockNote.ts)}, 마지막 ${fmtKstTime(blockNote.lastTs)} 기록. 봇은 중단된 동안 10분마다 이 줄을 다시 쓰고, 풀려도 따로 알리지 않습니다 (마지막 기록 뒤 11분이 지나면 이 표시는 사라집니다)`}
        >
          {fmtKstTime(blockNote.ts).slice(0, 5)}~{fmtKstTime(blockNote.lastTs).slice(0, 5)} 신규 매수 중단: {blockReasonKo(blockNote.text)}
        </span>
      )}
    </>
  );
  // [2026-12-08] (user 2026-12-08) 마지막 판정 of the left panel: the stage as a coloured badge, then one "항목 : 값" row each
  const lastJudge = (() => {
    if (!sideKind || !sideTl) return null;
    const le = sideTl.lastEval;
    // [2026-12-24] (user 2026-12-24) the bot said why it skipped this symbol's evaluation (r003 "신규 매수 평가 안 함 | ...")
    const sk = sideTl.evalSkip;
    const skipNote = sk ? (
      <p className="muted small" title={`봇 로그 그대로: "신규 매수 평가 안 함 | ${sk.why}" - 처음 ${fmtKstTime(sk.ts)}, 마지막 ${fmtKstTime(sk.lastTs)} 기록 (봇은 1시간마다 다시 씁니다). 봇은 실제 매수 한도(1주 가격 > 1회 주문 한도, 호가 1틱 / 가격 >= VWAP_LIVE_MAX_TICK_PCT)에 걸리는 종목은 1분봉 판정 전에 건너뛰어 판정 기록을 남기지 않습니다`}>
        ⓘ {le ? `${fmtKstTime(sk.lastTs).slice(0, 5)} 기록 · ` : '이 종목은 '}
        {SIDE_STRATEGY_KO[sideKind]} 신규 매수 평가를 하지 않습니다: {evalSkipKo(sk.why)}
      </p>
    ) : null;
    if (!le) {
      if (!(selected && evalRows && !sideTl.traced && sym?.watch !== 'backup')) return null;
      if (skipNote) return skipNote;
      // [2026-11-30] the reason the bot gave no rows: none at all for the method today or none for this symbol
      return (
        <p className="muted small" title="1분봉마다 어느 단계에서 멈췄는지는 봇(r003)이 strategy_eval 파일에 기록합니다. 실제 매수 판정은 정규장(09:00~15:30)에 합니다. VWAP 장전 매수(r001 VWAP_LIVE_NXT_PRE)는 12-03 부터 기본 꺼짐이고, 켠 경우에만 NXT 종목을 08:00~08:40 에도 판정합니다 (1분봉 21개가 쌓이는 08:21 무렵부터). 제어 매매 시간의 NXT 매매(ENABLE_NXT_TRADING)가 켜져 있고 VWAP 매매 시간이 프리 / 애프터이면 NXT 종목은 장후 15:35~19:30 에도 판정합니다. 실제 매매가 켜진 방식은 Edge AI 가 가상 매매 판정을 하지 않고, VWAP 는 실제와 가상을 함께 판정합니다 (실제 기록이 있으면 실제 기준으로 요약). 기록이 없는 동안은 봇이 로그에 남긴 신호 · 주문 · 보유 점검 · 청산만 표시합니다">
          {evalRes && evalRes.key === sideKey && evalRes.total === 0
            ? `ⓘ 오늘 ${SIDE_STRATEGY_KO[sideKind]} 판정 기록이 아직 없습니다${sideKind !== 'vrm' && modes[sideKind].live && !modes[sideKind].paper ? ' - 실제 매수 판정은 정규장(09:00~)부터' : ''}`
            : `ⓘ 이 종목은 ${SIDE_STRATEGY_KO[sideKind]} 판정 기록이 없습니다 (이 방식의 대상 종목이 아니거나 아직 판정 전)`}
        </p>
      );
    }
    const f = evalRowFields(le);
    return (
      <>
        {/* (agy P3) judged earlier today, skipped since (the price crossed a tick band / the per-order cap): the skip first */}
        {sk && sk.lastTs > le.ts && skipNote}
        <div className="tl-sec-h" title="봇이 마지막으로 판정한 1분봉에서 본 값 (봇 기록 그대로)">
          <span>마지막 판정 · {le.mode === 'paper' ? '가상' : '실제'}</span>
          <span className="mono">
            {typeof le.extra?.bar === 'string' ? `${le.extra.bar} 봉 · ` : ''}
            {fmtKstTime(le.ts)}
          </span>
        </div>
        <div className={`tl-stage ${f.ok ? 'ok' : f.warn ? 'warn' : 'stop'}`} title={evalRowKo(le)}>
          {f.ok ? '✓' : f.warn ? '?' : '✕'} {f.stage}
        </div>
        <dl className="tl-kv">
          {f.rows.map(([k, v]) => (
            <div key={k} title={v}>
              <dt>{k}</dt>
              <dd className={k === '사유' ? 'mono warn' : k === '조건' ? 'mono' : ''}>{v}</dd>
            </div>
          ))}
        </dl>
      </>
    );
  })();

  // ---- [2026-12-08] (user 2026-12-08) layout: one top row (methods, rule notes, replay), every text in a fixed left panel, the four
  // charts on the right in one scroll area sharing the time axis; jump chips scroll to a chart and follow the scroll position
  const buys = trades.filter((t) => t.side === 'BUY');
  const sells = trades.filter((t) => t.side === 'SELL');
  const tradeLine = (t: Trade) => (
    <div key={`${t.ts}-${t.side}-${t.price}`} title={t.raw}>
      <dt>
        <i className="tl-fill-dot" style={{ background: fillColor(t) }} />
        {t.paper ? '가상 ' : t.hand ? '직접 ' : ''}
        {t.side === 'BUY' ? '매수' : '매도'}
      </dt>
      <dd className="mono">
        {fmtKstTime(t.ts).slice(0, 5)} · {Number.isFinite(t.price) ? `${t.approx ? '≈' : ''}${fmtInt(t.price)}` : '-'}
      </dd>
    </div>
  );
  const dockPt = pinBuy || pinSell || hovBuy || hovSell;
  const dockSide: '매수' | '매도' = dockPt && (dockPt === pinSell || (!pinBuy && !pinSell && !hovBuy)) ? '매도' : '매수';
  const hasOsc = priceBoxH > (layout.priceH ?? TL_PRICE_H) + 4;
  const jumps: [JumpKey, string, boolean][] = [
    ['buy', '매수 판정', true],
    ['price', '주가', true],
    ['osc', '보조지표', hasOsc],
    ['sell', '매도 평가', true],
  ];
  return (
    <div className="timeline tl2">
      <div ref={topRow} className={oneRow ? 'tl-top one-row' : 'tl-top'}>
        {methodSeg}
        <div className="tl-top-notes">{topBadges}</div>
        {showReplay && (
          <div className="tl-top-replay">
            <ReplayBar />
          </div>
        )}
      </div>
      <div className="tl-body" style={{ ['--tl-side' as string]: `${sideW}px` }}>
        <aside className="tl-side">
          <section className="tl-sec">
            <div className="tl-sym">
              <SymbolPicker allowAll={false} only={methodOnly} pending={pending} />
              {sym?.nxt && <NxtMark />}
            </div>
            {selected && <PriceTag code={selected} detail />}
            <AutoView only={methodOnly} />
          </section>
          {selected && lastJudge && <section className="tl-sec">{lastJudge}</section>}
          {selected && (
            <section className="tl-sec">
              <div className="tl-sec-h">
                <span>오늘 거래 · {methodKo}</span>
                <span title="최근 2,000건">이벤트 {events.length.toLocaleString()}건</span>
              </div>
              <dl className="tl-kv">
                {trades.slice(-6).map(tradeLine)}
                {trades.length > 6 && (
                  <div className="muted small">
                    <dt />
                    <dd>앞의 {trades.length - 6}건은 아래 체결 표에</dd>
                  </div>
                )}
                <div>
                  <dt>실제 거래</dt>
                  <dd>
                    {realN}건{paperN ? ` · 가상 ${paperN}건` : ''}
                    {buys.length || sells.length ? ` (매수 ${buys.length} / 매도 ${sells.length})` : ''}
                  </dd>
                </div>
                {realSold && (
                  <div title={`${methodKo} 실제 매도${net ? ', 제세금 포함' : ''}`}>
                    <dt>실현 손익</dt>
                    <dd className={pnlClass(realPnl)}>
                      {fmtKrw(realPnl)}
                      {realSells.length === 1 && Number.isFinite(realSells[0].pnlPct as number) ? ` (${(realSells[0].pnlPct as number) > 0 ? '+' : ''}${(realSells[0].pnlPct as number).toFixed(2)}%)` : ''}
                    </dd>
                  </div>
                )}
              </dl>
              {buyHead}
              {otherHolder && (
                <span className="badge-warn" title="오늘 이 종목을 산 봇 매매 방식 (마지막 매수 기준). 매도 판단은 그 방식이 합니다">
                  보유분은 {TRADE_STRATEGY_KO[otherHolder]} 매수분{' '}
                  <button type="button" className="small" onClick={() => setMethodPick(otherHolder)}>
                    {TRADE_STRATEGY_KO[otherHolder]} 탭에서 보기
                  </button>
                </span>
              )}
            </section>
          )}
          {selected && (
            <section className="tl-sec tl-grow">
              <div className="tl-sec-h">
                <span>선택한 점</span>
                {(pinBuy || pinSell) && (
                  <button
                    className="pin-chip"
                    onClick={() => {
                      setPinBuy(null);
                      setPinSell(null);
                    }}
                    title="고정 해제 (차트의 빈 곳을 눌러도 해제)"
                  >
                    고정 ✕
                  </button>
                )}
              </div>
              <TipDock pt={dockPt} side={dockSide} pinned={!!(pinBuy || pinSell) && dockPt === (pinBuy || pinSell)} />
            </section>
          )}
          {selected && (
            <section className="tl-sec">
              <div className="tl-sec-h">
                <span>차트 설정</span>
                <span className="tl-sec-h-r">
                  <span className="mono">
                    {fmtKstTime(full[0]).slice(0, 5)} ~ {fmtKstTime(full[1]).slice(0, 5)}
                  </span>
                  {/* [2026-12-09] (user 2026-12-09) the view range picker in the header: one row less */}
                  {fullLen > 30 * 60000 && (
                    <select value={span} onChange={(e) => setSpan(Number(e.target.value))} title="보기 범위: 차트 넷(매수 판정·주가·보조지표·매도 평가)의 시간 범위">
                      {[
                        [0, '전체'],
                        [2 * 3600000, '2시간'],
                        [3600000, '1시간'],
                        [1800000, '30분'],
                      ].map(([v, label]) => (
                        <option key={v} value={v}>
                          {label}
                        </option>
                      ))}
                    </select>
                  )}
                </span>
              </div>
              {fullLen > 30 * 60000 && (zoomOk || win > 0) && (
                <div className="time-window">
                  {zoomOk && (
                    <button className="small" onClick={() => setZoom(null)} title="확대를 풀고 고른 범위로 돌아갑니다 (주가 차트 더블클릭도 같음)">
                      전체 보기
                    </button>
                  )}
                  {!zoomOk && win > 0 && <input type="range" min={0} max={100} step={0.5} value={startPct} onChange={(e) => setStartPct(Number(e.target.value))} title="좌우로 끌어 시간대 이동" />}
                </div>
              )}
              <div className="tl-kind">
                <div className="seg">
                  {KIND_LABEL.map(([k, label]) => (
                    <button key={k} className={chart.kind === k ? 'on' : ''} onClick={() => setChart({ kind: k })}>
                      {label}
                    </button>
                  ))}
                </div>
                {chart.kind === 'tick' && (
                  <select value={chart.tickN} onChange={(e) => setChart({ tickN: Number(e.target.value) })} title="봉 하나에 들어가는 체결 수">
                    {TICK_SIZES.map((v) => (
                      <option key={v} value={v}>
                        {v}틱
                      </option>
                    ))}
                  </select>
                )}
                {chart.kind === 'min' && (
                  <select value={chart.minN} onChange={(e) => setChart({ minN: Number(e.target.value) })} title="봉 하나의 분">
                    {MIN_SIZES.map((v) => (
                      <option key={v} value={v}>
                        {v}분
                      </option>
                    ))}
                  </select>
                )}
              </div>
              <IndicatorToggles value={chart.ind} onChange={(ind) => setChart({ ind })} kind={chart.kind} />
            </section>
          )}
          {selected && (priceLoading || price?.ok) && (
            <section className="tl-sec tl-note" title="주가 차트: Ctrl+휠 = 시간축 확대/축소, Shift+휠·끌기 = 좌우 이동, Ctrl+끌기 = 구간 확대, 더블클릭 = 전체 (그냥 휠 = 화면 스크롤)">
              {priceLoading ? (
                <span>주가 불러오는 중…</span>
              ) : price?.ok ? (
                <>
                  <span>
                    ⓘ {`${SOURCE_LABEL[price.source || ''] || ''} · ${price.bars.length.toLocaleString()}봉${price.warm?.length ? ` (+ 지표 예열 ${ymdShort(price.warmDate || '')} ${price.warm.length}봉)` : ''}${chart.kind === 'tick' || chart.kind === 'min' ? '' : ` · ${ymdShort(day)}까지`}`}
                  </span>
                  {price.note && <span title={price.note}>{price.note}</span>}
                </>
              ) : null}
            </section>
          )}
        </aside>
        <div className="tl-split" onPointerDown={startSideDrag} onDoubleClick={() => setSideW(SIDE_W_DEFAULT)} title="끌어서 왼쪽 패널 폭 조절 · 더블클릭 = 기본 폭" />
        <div className="tl-main">
          {!selected && <div className="empty">종목을 선택하세요.</div>}
          {selected && (
            <>
              <div className="tl-jump">
                <span className="seg">
                  {jumps.map(([k, label, ok], i) => (
                    <button key={k} className={jumpOn === k ? 'on' : ''} disabled={!ok} onClick={() => jumpTo(k)} title={ok ? `${label} 차트로 이동` : '보조지표가 꺼져 있습니다 (왼쪽 차트 설정)'}>
                      {'①②③④'[i]} {label}
                    </button>
                  ))}
                </span>
                {zoomOk && (
                  <span className="badge-warn" title="주가 차트에서 Ctrl+휠 또는 Ctrl+끌기로 확대한 구간 (그냥 끌면 좌우 이동, Shift+휠 좌우 이동)">
                    확대 {fmtKstTime(domain[0]).slice(0, 5)} ~ {fmtKstTime(domain[1]).slice(0, 5)}
                  </span>
                )}
                {!zoomOk && win > 0 && (
                  <span className="mono small muted">
                    {fmtKstTime(domain[0]).slice(0, 5)} ~ {fmtKstTime(domain[1]).slice(0, 5)}
                  </span>
                )}
                {price?.fill && (
                  <span className={`fill-badge ${price.fill.state}`} title={fillTitle(price.fill)}>
                    {fillText(price.fill)}
                  </span>
                )}
                {/* [2026-12-05] 축소 / 확대 (user 2026-12-05) - every chart follows, the bar below scrolls the span */}
                <span className="seg tl-zoom">
                  <button onClick={() => zoomBy(2)} disabled={!zoomed} title="축소 - 보이는 시간을 2배로 (끝까지 줄이면 전체)">
                    − 축소
                  </button>
                  <button onClick={() => zoomBy(0.5)} disabled={domLen <= 5 * 60000 + 1000} title="확대 - 보이는 시간을 절반으로 (가운데 기준) · 확대하면 아래 막대로 좌우 이동">
                    + 확대
                  </button>
                </span>
              </div>
              {zoomed && (
                <div className="tl-hscroll" ref={scrollBox} onScroll={(e) => onScrollBar(e.currentTarget)} title="좌우로 끌어 시간대 이동">
                  <div style={{ width: `${(fullLen / domLen) * 100}%` }} />
                </div>
              )}
              <div className="charts tl-scroll" ref={scrollArea} onScroll={onChartsScroll}>
                <section ref={secBuy} className="tl-chart-sec">
                  <div className="chart-head">
                    <h4>① {sideKind ? `${SIDE_STRATEGY_KO[sideKind]} 매수 판정 · 1분봉마다 멈춘 단계` : '매수 평가 · 도달 깊이 (조건 평가 순서)'}</h4>
                    <YPick
                      side={sideKind ? `${SIDE_STRATEGY_KO[sideKind]} 매수` : '매수'}
                      rows={buyRows}
                      shown={shownRows.length}
                      hidden={hiddenKeys}
                      setHidden={pick.setBuyHidden}
                      evalOnly={pick.buyEvalOnly}
                      setEvalOnly={pick.setBuyEvalOnly}
                      evaluated={buyKeysWithEvents}
                      loading={buyRowsLoading}
                    />
                    {/* [2026-11-12] legend at the right end of the head row */}
                    <span className="tl-legend">
                      {SERIES.map((s) => (
                        <span key={s.key}>
                          <i style={{ background: s.color }} />
                          {s.label}
                        </span>
                      ))}
                    </span>
                  </div>
                  <div className="chart-buy" style={{ height: buyH }}>
                    <ResponsiveContainer>
                      <ScatterChart
                        margin={{ top: FILL_BAND, right: PLOT_RIGHT + LABEL_COL, bottom: 8, left: 8 }}
                        onMouseMove={(e) => setHovBuy(nearestPt(e, buyPts, buyScales.current))}
                        onMouseLeave={() => setHovBuy(null)}
                        onClick={(e) => {
                          setPinBuy(nearestPt(e, buyPts, buyScales.current));
                          setPinSell(null);
                        }}
                      >
                        <CartesianGrid stroke="var(--grid)" />
                        <XAxis type="number" dataKey="x" domain={domain} allowDataOverflow ticks={xTicks} tickFormatter={(v) => fmtKstTime(v).slice(0, 5)} stroke="var(--text-3)" fontSize={11} scale="time" />
                        <YAxis type="number" dataKey="y" domain={[0, Math.max(1, shownRows.length - 1)]} ticks={[...Array(shownRows.length).keys()]} tickFormatter={buyLabel} width={axisW} stroke="var(--text-3)" fontSize={10} interval={0} />
                        <Tooltip content={() => null} isAnimationActive={false} />
                        {markers}
                        <Customized component={markerLabelsEl} />
                        {pinBuy && <ReferenceLine x={pinBuy.x} stroke="var(--accent)" strokeWidth={1.5} />}
                        {crossT !== null && <ReferenceLine x={crossT} stroke="var(--text-2)" strokeDasharray="3 3" ifOverflow="hidden" />}
                        {buySeries.map((s) => (
                          <Scatter key={s.key} name={s.label} data={s.data} fill={s.color} shape={s.shape} isAnimationActive={false} />
                        ))}
                        {/* [2026-11-17] focus rings: pinned dot (accent) and the dot under the cursor */}
                        {pinBuy && <ReferenceDot x={pinBuy.x} y={pinBuy.y} r={9} fill="none" stroke="var(--accent)" strokeWidth={2.5} ifOverflow="hidden" />}
                        {hovBuy && hovBuy !== pinBuy && <ReferenceDot x={hovBuy.x} y={hovBuy.y} r={9} fill="none" stroke="var(--text)" strokeWidth={2} ifOverflow="hidden" />}
                        <Customized component={grabBuyScales} />
                      </ScatterChart>
                    </ResponsiveContainer>
                  </div>
                  <HeightGrip
                    height={buyH}
                    min={GRIP_MIN}
                    max={GRIP_MAX}
                    onChange={(h) => setLayout({ buyRowH: rowHOf(h, BUY_BASE_H, buyN), buyH: undefined })}
                    onReset={() => setLayout({ buyRowH: undefined, buyH: undefined })}
                  />
                </section>
                <section ref={secPrice} className="tl-chart-sec">
                  <div className="price-head">
                    <h4>② 주가 · {KIND_LABEL.find(([k]) => k === chart.kind)?.[1] || ''}{chart.kind === 'tick' ? ` ${chart.tickN}틱` : chart.kind === 'min' ? ` ${chart.minN}분` : ''}</h4>
                    {intradayKind && intradayDomain && <span className="muted small">매수 판정과 같은 시간축</span>}
                  </div>
                  <div className="chart-price" style={{ height: priceBoxH }}>
                    {price && !price.ok && <div className="empty small">{price.error}</div>}
                    {price?.ok && shownBars.length === 0 && <div className="empty small">{price.bars.length ? '재현 시각까지의 봉이 없습니다.' : '봉이 없습니다.'}</div>}
                    {price?.ok && shownBars.length > 0 && (
                      <PriceChart
                        bars={shownBars}
                        drawKey={selected}
                        height={priceBoxH}
                        left={8 + axisW}
                        oscHeight={TL_OSC_H}
                        oscHeights={layout.osc}
                        onResizePane={(k, h) => (k === 'price' ? setLayout({ priceH: h }) : setLayout({ osc: { [k]: h } }))}
                        warm={price.warm}
                        warmBot={price.warmBot}
                        indicators={chart.ind}
                        kind={chart.kind}
                        n={chartN}
                        domain={intradayDomain}
                        xTicks={xTicks}
                        onZoom={intradayKind ? setZoom : undefined}
                        zoomLimit={full}
                        trades={intradayKind ? dayTrades : trades}
                        tradeTip={(t) => tradeTip(t, useStore.getState().conditions)}
                        buyPrice={acctRow ? acctRow.avg : sideTl ? (sideHold?.avg ?? paperOpen?.entry) : holder.real === 'rule' || !holder.real ? sym?.position?.buyPrice : undefined}
                        levels={sellLevels}
                        date={day}
                        hoverTime={hovBuy ? hovBuy.ev.ts : hovSell ? hovSell.ev.ts : null}
                        onHover={(i) => {
                          // only tick / minute bars share the evaluation charts' time axis
                          const b = i === null || !intradayKind ? undefined : shownBars[i];
                          const t = b ? b.t : null;
                          setPriceHovT((cur) => (cur === t ? cur : t));
                        }}
                      />
                    )}
                  </div>
                </section>
                <section ref={secSell} className="tl-chart-sec">
                  <div className="chart-head">
                    <h4>④ {sideKind ? `${SIDE_STRATEGY_KO[sideKind]} 매도 평가 · 보유 점검 · 청산 (봇 기록)` : '규칙 매매 매도 평가 (보유 중 발동/보류)'}</h4>
                    {sellHead}
                    {sideKind && holder.paper.includes(sideKind) && !paperOpen && !sideHold && <span className="muted small">가상 보유 중 (봇 기록)</span>}
                    <YPick
                      side={sideKind ? `${SIDE_STRATEGY_KO[sideKind]} 매도` : '매도'}
                      rows={sellRows}
                      shown={shownSellRows.length}
                      hidden={sellHiddenKeys}
                      setHidden={pick.setSellHidden}
                      evalOnly={pick.sellEvalOnly}
                      setEvalOnly={pick.setSellEvalOnly}
                      evaluated={sellKeysWithEvents}
                      loading={sellRowsLoading}
                    />
                    {/* [2026-11-30] legend of the sell dots (the method's own words) */}
                    <span className="tl-legend">
                      <span>
                        <i className="sq" style={{ background: 'var(--st-fail)' }} />
                        {sideKind ? '청산 결정' : '발동'}
                      </span>
                      <span>
                        <i className="sq" style={{ background: 'var(--st-hold)' }} />
                        {sideKind ? '보유 점검' : '보류'}
                      </span>
                      <span>
                        <i className="sq" style={{ background: 'var(--st-idle)' }} />
                        {sideKind ? '체결 · 직접 매도 기록' : '정보'}
                      </span>
                    </span>
                  </div>
                  <div className="chart-sell" style={{ height: sellH }}>
                    {sellPts.length === 0 && trades.length === 0 ? (
                      <div className="empty small">
                        {sideKind ? `이 종목의 ${SIDE_STRATEGY_KO[sideKind]} 보유 / 청산 기록이 없습니다.` : '오늘 이 종목의 규칙 매매 매도 평가 로그가 없습니다.'}
                        {otherHolder ? ` 보유분은 ${TRADE_STRATEGY_KO[otherHolder]} 매수분이라 ${TRADE_STRATEGY_KO[otherHolder]} 탭에 매도 평가가 있습니다.` : ''}
                      </div>
                    ) : (
                      <ResponsiveContainer>
                        <ScatterChart
                          margin={{ top: FILL_BAND, right: PLOT_RIGHT + LABEL_COL, bottom: 8, left: 8 }}
                          onMouseMove={(e) => setHovSell(nearestPt(e, sellShownPts, sellScales.current))}
                          onMouseLeave={() => setHovSell(null)}
                          onClick={(e) => {
                            setPinSell(nearestPt(e, sellShownPts, sellScales.current));
                            setPinBuy(null);
                          }}
                        >
                          <CartesianGrid stroke="var(--grid)" />
                          <XAxis type="number" dataKey="x" domain={domain} allowDataOverflow ticks={xTicks} tickFormatter={(v) => fmtKstTime(v).slice(0, 5)} stroke="var(--text-3)" fontSize={11} scale="time" />
                          <YAxis type="number" dataKey="y" domain={[0, Math.max(1, shownSellRows.length - 1)]} ticks={[...Array(shownSellRows.length).keys()]} tickFormatter={sellLabel} width={axisW} stroke="var(--text-3)" fontSize={10} interval={0} />
                          <Tooltip content={() => null} isAnimationActive={false} />
                          {markers}
                          <Customized component={markerLabelsEl} />
                          {pinSell && <ReferenceLine x={pinSell.x} stroke="var(--accent)" strokeWidth={1.5} />}
                          {crossT !== null && <ReferenceLine x={crossT} stroke="var(--text-2)" strokeDasharray="3 3" ifOverflow="hidden" />}
                          <Scatter name="발동" data={sellSeries.pass} fill="var(--st-fail)" shape="cross" isAnimationActive={false} />
                          <Scatter name="보류" data={sellSeries.hold} fill="var(--st-hold)" shape="diamond" isAnimationActive={false} />
                          <Scatter name="정보" data={sellSeries.info} fill="var(--st-idle)" shape="square" isAnimationActive={false} />
                          {pinSell && <ReferenceDot x={pinSell.x} y={pinSell.y} r={9} fill="none" stroke="var(--accent)" strokeWidth={2.5} ifOverflow="hidden" />}
                          {hovSell && hovSell !== pinSell && <ReferenceDot x={hovSell.x} y={hovSell.y} r={9} fill="none" stroke="var(--text)" strokeWidth={2} ifOverflow="hidden" />}
                          <Customized component={grabSellScales} />
                        </ScatterChart>
                      </ResponsiveContainer>
                    )}
                  </div>
                  <HeightGrip
                    height={sellH}
                    min={GRIP_MIN}
                    max={GRIP_MAX}
                    onChange={(h) => setLayout({ sellRowH: rowHOf(h, SELL_BASE_H, sellN), sellH: undefined })}
                    onReset={() => setLayout({ sellRowH: undefined, sellH: undefined })}
                  />
                {trades.length > 0 && (
                  <div className="cols-scroll">
                  <ColReset cols={tlCols} />
                  <table {...colTable(tlCols, 'grid compact')}>
                    <ColGroup cols={tlCols} />
                    <thead>
                      <ColTr cols={tlCols} head>
                        <th>시각<ColGrip cols={tlCols} i={0} /></th>
                        <th>구분<ColGrip cols={tlCols} i={1} /></th>
                        <th className="num">가격<ColGrip cols={tlCols} i={2} /></th>
                        <th className="num">수량<ColGrip cols={tlCols} i={3} /></th>
                        <th>사유 / 조건<ColGrip cols={tlCols} i={4} /></th>
                        <th className="num">손익{net ? ' (순)' : ''}<ColGrip cols={tlCols} i={5} /></th>
                      </ColTr>
                    </thead>
                    <tbody>
                      {(() => {
                        // [2026-12-07] (user 2026-12-07) the sum of the fills below on top: buys / sells (paper apart), winners / losers and
                        // the mean rate of the sells, and the KRW sum of the sells that have one (paper sells carry a rate only)
                        const buys = trades.filter((t) => t.side === 'BUY');
                        const sells = trades.filter((t) => t.side === 'SELL');
                        const rated = sells.filter((t) => Number.isFinite(t.pnlPct as number));
                        const withKrw = sells.filter((t) => Number.isFinite(t.pnlKrw as number));
                        const krw = withKrw.reduce((a, t) => a + (t.pnlKrw as number), 0);
                        const mean = rated.length ? rated.reduce((a, t) => a + (t.pnlPct as number), 0) / rated.length : undefined;
                        const win = rated.filter((t) => (t.pnlPct as number) > 0).length;
                        const lose = rated.filter((t) => (t.pnlPct as number) < 0).length;
                        const paperOf = (xs: Trade[]) => xs.filter((t) => t.paper).length;
                        return (
                          <ColTr cols={tlCols} className="row-total" title={`이 종목 체결 합계${net ? ' (순손익)' : ''} - 평균 = 매도 거래당 평균 수익률, 금액 = 금액이 있는 매도(실제 체결)만`}>
                            <td>합계</td>
                            <td>
                              매수 {buys.length}
                              {paperOf(buys) ? ` (가상 ${paperOf(buys)})` : ''} · 매도 {sells.length}
                              {paperOf(sells) ? ` (가상 ${paperOf(sells)})` : ''}
                            </td>
                            <td />
                            <td />
                            <td>{rated.length ? `이익 ${win} / 손실 ${lose} · 평균 ${mean! >= 0 ? '+' : ''}${mean!.toFixed(2)}%` : '-'}</td>
                            <td className={`num ${pnlClass(withKrw.length ? krw : mean)}`}>
                              {withKrw.length ? fmtKrw(krw) : rated.length ? `합 ${rated.reduce((a, t) => a + (t.pnlPct as number), 0).toFixed(2)}%p` : '-'}
                            </td>
                          </ColTr>
                        );
                      })()}
                      {trades.map((t, i) => (
                        <ColTr cols={tlCols} key={i} title={t.raw}>
                          <td className="mono">{fmtKstTime(t.ts)}</td>
                          <td>
                            {t.paper ? '가상 ' : t.hand ? '직접 ' : ''}
                            {t.side === 'BUY' ? '매수' : '매도'}
                          </td>
                          <td className="num">{fmtInt(t.price)}</td>
                          <td className="num">{Number.isFinite(t.qty) ? fmtInt(t.qty) : '-'}</td>
                          <td>
                            {/* [2026-11-30] a side method's sell: its own exit reason (the rule sell conditions are not its words) */}
                            {t.side === 'SELL' && !sideKind ? condTitle(conditions, 'sell', t.condKey) + ' · ' : ''}
                            {t.side === 'SELL' && sideKind && !t.paper ? exitReasonKo(t.reason) : t.reason}
                            {t.side === 'SELL' && t.buyTs && t.ts > t.buyTs ? <span className="muted"> · 보유 {Math.round((t.ts - t.buyTs) / 60000)}분</span> : null}
                          </td>
                          <td className="num">
                            {t.side === 'SELL' ? (Number.isFinite(t.pnlKrw as number) ? `${fmtKrw(t.pnlKrw)} (${t.pnlPct?.toFixed(2)}%)` : Number.isFinite(t.pnlPct as number) ? `${(t.pnlPct as number).toFixed(2)}%` : '-') : ''}
                          </td>
                        </ColTr>
                      ))}
                    </tbody>
                  </table>
                  </div>
                )}
                </section>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}

/** [2026-11-30] recharts <Customized> renderer: the fill labels beside their lines, in lanes from the top of the plot (layoutLanes)
 *  on a backing box, so labels of near fills never overlap (fills outside the visible span are left out) */
function markerLabels(trades: Trade[]) {
  return (props: unknown) => {
    const p = props as { xAxisMap?: Record<string, { scale?: (v: number) => number }>; offset?: { top: number; left: number; width: number; height: number } };
    const sx = Object.values(p.xAxisMap || {})[0]?.scale;
    const o = p.offset;
    if (!sx || !o) return null;
    const left = o.left;
    const right = o.left + o.width;
    const shown = trades.map((t) => ({ t, x: sx(t.ts), text: tradeLabel(t) })).filter((m) => Number.isFinite(m.x) && m.x >= left && m.x <= right);
    if (!shown.length) return null;
    const placed = layoutLanes(shown.map((m) => ({ x: m.x, w: textWidth(m.text) })), left, right);
    const LANE_H = 15;
    // [2026-12-07] (user 2026-12-07) every fill (buy / sell, real / paper, every method): a dot where it happened and a leader line
    // to its label, all in the band ABOVE the plot (FILL_BAND, the chart's top margin) so nothing covers the evaluation dots - dots
    // on two rows when close, labels on two lanes there (a third lane and more go into the plot). Lines first, then the label
    // boxes over them, then the dots. Dot / line: buy cyan, sell magenta (--fill-buy / --fill-sell, as on the price chart); the
    // label text of a sell is red / blue by its result
    const DOT_GAP = 11;
    const rowY = [o.top - FILL_BAND + 8, o.top - FILL_BAND + 17];
    const dotRow: number[] = [];
    const lastX = [-Infinity, -Infinity];
    shown.map((m, i) => ({ x: m.x, i })).sort((u, v) => u.x - v.x).forEach(({ x, i }) => {
      const r = x - lastX[0] >= DOT_GAP ? 0 : x - lastX[1] >= DOT_GAP ? 1 : 0;
      dotRow[i] = r;
      lastX[r] = x;
    });
    const laneY = (lane: number) => (lane < 2 ? o.top - FILL_BAND + 36 + lane * LANE_H : o.top + 12 + (lane - 2) * LANE_H);
    const rows = shown.map((m, i) => {
      const pl = placed[i];
      return { m, pl, y: laneY(pl.lane), mark: fillColor(m.t), text: tradeTextColor(m.t), lx: pl.anchor === 'end' ? pl.x1 : pl.x0, dy: rowY[dotRow[i]] };
    });
    const inPlot = (y: number) => y <= o.top + o.height;
    return (
      <g className="tl-fill-labels" pointerEvents="none">
        {rows.map((r, i) =>
          inPlot(r.y) ? (
            <g key={`l${i}`}>
              <line x1={r.m.x} y1={r.dy} x2={r.m.x} y2={o.top} stroke={r.mark} strokeWidth={1} strokeDasharray="1 3" />
              <line x1={r.m.x} y1={r.dy} x2={r.lx} y2={r.y - 4} stroke={r.mark} strokeWidth={1} opacity={0.8} />
            </g>
          ) : null,
        )}
        {rows.map((r, i) =>
          inPlot(r.y) ? (
            <g key={`t${i}`}>
              <rect x={r.pl.x0 - 2} y={r.y - 11} width={r.pl.x1 - r.pl.x0 + 4} height={14} rx={3} fill="var(--surface)" opacity={0.95} stroke={r.mark} strokeWidth={0.8} />
              <text x={r.pl.x} y={r.y} textAnchor={r.pl.anchor} fill={r.text} fontSize={11}>
                {r.m.text}
              </text>
            </g>
          ) : null,
        )}
        {rows.map((r, i) => (
          <circle key={`d${i}`} cx={r.m.x} cy={r.dy} r={4} fill={r.mark} stroke="var(--surface)" strokeWidth={1.2} opacity={r.m.t.paper ? 0.85 : 1} />
        ))}
      </g>
    );
  };
}

/** [2026-12-07] the band above the evaluation plots that holds the fill dots and the first two label lanes (their top margin) */
const FILL_BAND = 62;

/** [2026-12-07] (user 2026-12-07: the buy dot was green on the evaluation chart and red on the price chart) a fill mark's colour,
 *  the same on every chart: buy cyan, sell magenta - not red / blue, which mean gain / loss */
function fillColor(t: Trade): string {
  return t.side === 'BUY' ? 'var(--fill-buy)' : 'var(--fill-sell)';
}

/** a fill label's text colour: a sell is red for a profit (익절), blue for a loss (손절) - time exits by their result; a buy (and a
 *  sell without a result) takes its mark colour */
function tradeTextColor(t: Trade): string {
  if (t.side === 'SELL') {
    if (Number.isFinite(t.pnlPct)) return (t.pnlPct as number) >= 0 ? 'var(--gain)' : 'var(--loss)';
    if (t.paper && t.reason.includes('익절')) return 'var(--gain)';
    if (t.paper && t.reason.includes('손절')) return 'var(--loss)';
  }
  return fillColor(t);
}

/** fill marker text: "매수 22,133" / "매도 22,450 (+1.43%) AUX_REVERSAL_SCORE" */
function tradeLabel(t: Trade): string {
  const price = Number.isFinite(t.price) ? ` ${t.approx ? '≈' : ''}${fmtInt(t.price)}` : '';
  // [2026-11-27] a paper trade and an order-price (not confirmed average) buy say so on the marker
  if (t.paper) {
    if (t.side === 'BUY') return `가상 매수${price}`;
    const why = t.reason.replace(/^가상\s*/, '');   // [2026-12-07] the exit: 익절 / 손절 / 시간 청산 ...
    return `가상 매도${price}${Number.isFinite(t.pnlPct) ? ` (${(t.pnlPct as number) >= 0 ? '+' : ''}${(t.pnlPct as number).toFixed(2)}%)` : ''}${why ? ` ${why}` : ''}`;
  }
  if (t.side === 'BUY') return `매수${price}${t.approx ? ' (주문가)' : ''}`;
  const pct = Number.isFinite(t.pnlPct) ? ` (${(t.pnlPct as number) >= 0 ? '+' : ''}${(t.pnlPct as number).toFixed(2)}%)` : '';
  if (t.hand) return `직접 매도${price}${pct}`; // [2026-11-27] the method's shares sold by hand (the bot's record)
  return `매도${price}${pct} ${t.reason.slice(0, 18)}`.trim();
}

const ymdShort = (ymd: string) => (ymd ? `${ymd.slice(4, 6)}-${ymd.slice(6, 8)}` : '');
