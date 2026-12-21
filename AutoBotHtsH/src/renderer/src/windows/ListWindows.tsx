// Update log
// - [2026-12-15] type=fix (Index window: the daily chart stopped at 11-20 (user 2026-12-15) - its chart calls never asked for a
//   refresh, so the main process kept answering from the disk cache saved that day. Every chart call of the window now carries
//   refresh: true (idxChartReq): a cached chart gets the newest page merged, no cache = the full load)
// - [2026-11-30] type=feat (Index chart limit bands (user 2026-11-30: 상한가 / 하한가 구간 like the chart window): KOSPI / KOSDAQ ->
//   서킷브레이커 1단계 (-8 %) and below, 코스피200 선물 -> its +/-8 % daily limits, 나스닥100 (ETF) -> the ETF's +/-30 % limits; none for
//   KOSPI200 (no circuit breaker of its own), VKOSPI, the CME futures, USD/KRW and sector charts)
// - [2026-11-30] type=feat (Index window, recommended round 4 (user batch choice): the 업종 panel shows 오늘 / 1주 / 1개월 change
//   (sectorReturns) as a list or a heatmap (opts.idxSecPer / idxSecView); 알림 rules per card (change % or value, at / above or below;
//   opts.idxAlerts; once a day, Windows notification + beep, display only); 분할: a second card's chart under the main one (opts.idxSplit))
// - [2026-11-30] type=feat (Index window, recommended round 3 (user batch choice): panes 증시자금 (고객예탁금 / 신용융자) and 거래대금 for the
//   KOSPI / KOSDAQ / KOSPI200 cards (day..year bars); 예상지수 on those cards during the auctions (08:30 - 09:00, 15:20 - 15:30); a VI
//   button with today's VI stocks of the market (active ones first in count; a click opens the stock's chart))
// - [2026-11-30] type=feat (Index window, recommended round 2 (user batch choice): cards VKOSPI, 코스피200 선물 (front contract: price,
//   시장 베이시스, 미결제약정, 만기) and 원/달러 (day..year charts only); pane 베이시스 (futures - KOSPI200) on the futures card; 비교
//   select: another index / futures / USD-KRW drawn over the chart as a dashed line from the first visible bar (opts.idxCmp))
// - [2026-11-30] type=feat (Index window, recommended round 1 (user 2026-11-30 batch choice): panes 상한·하한 / 신고·신저 / ADR (20일) and
//   투자자 누적 on minute bars (today's recorded running totals) for the KOSPI / KOSDAQ / KOSPI200 cards - all from the app's market record
//   (indexBreadth). The line under the toolbar adds 신고가 / 신저가 counts (names in the tooltip, 30+ when the ranking is full))
// - [2026-11-30] type=feat (Index window: 시장 등락 종목 수 추이 (user 2026-11-30) - pane 등락 종목 in the 지표 menu for the KOSPI / KOSDAQ /
//   KOSPI200 cards: 상승 / 하락 / 차이 over time. KIS has no history of the counts, so they are the ones this app recorded (indexBreadth:
//   minute bars today's samples, day..year bars one count per recorded day); the toolbar says since when / how many days)
// - [2026-11-30] type=feat (Index window: 업종별 등락률 (user 2026-11-30) - a panel right of the chart with the industry sectors of the
//   KOSPI / KOSDAQ / KOSPI200 card (국내업종 구분별전체시세, every 30 s): change % with a bar, sorted by change or by sector code
//   (opts.idxSecSort), 업종 button shows / hides it (opts.idxSec, on at first). A click on a sector draws that sector's chart (every bar
//   kind, all chart options; opts.idxSub, kept per card) - a click on the card or on ✕ goes back to the index. The market's 투자자 /
//   프로그램 panes are left out while a sector is drawn (they are the market's, not the sector's))
// - [2026-11-30] type=feat (Index window: 프로그램 매매동향 (user 2026-11-30) - pane 프로그램 in the 지표 menu for the KOSPI / KOSDAQ /
//   KOSPI200 cards: 전체 / 비차익 / 차익 net buying of the market, 억원 (프로그램매매 종합현황). Day..year bars: summed over the 1개월 /
//   3개월 / 6개월 / 1년 choice shared with 투자자 누적; minute bars: today's running total (KIS gives the last 30 minutes only - the
//   earlier minutes are the ones collected while the app asked, every minute while a domestic card is shown). The 순매수 line under
//   the toolbar adds 프로그램 전체 / 비차익 / 차익)
// - [2026-11-30] type=feat (Index window: 투자자 매매동향 (user 2026-11-30) - the chart window's 투자자 누적 pane in the 지표 menu for the
//   KOSPI / KOSDAQ / KOSPI200 cards (market net buying of 개인 / 외국인 / 기관, 억원, 시장별 투자자매매동향) and the ETF card (the ETF's own,
//   shares); 1개월 / 3개월 / 6개월 / 1년 buttons (opts.idxInvM); day..year bars only like the chart window. A line under the toolbar gives
//   the latest day's net buying of the index's market (every bar kind). Not for the futures card (no investor data))
// - [2026-11-30] type=feat (Index window chart (user 2026-11-30: crosshair + tooltip, and the recommended extras): 십자선 / 툴팁 check
//   boxes in the 지표 menu (on at first, opts.idxCross / idxTip); index values with 2 decimals on the axis, tags, OHLC line and tooltip
//   (they were rounded to whole points); the change % / 전일 종가 line count from the official previous close (index quote, futures
//   quote, ETF base price); ⟲ resets zoom and pan, the zoom is kept per card + bar size while the window is open; the toolbar shows the
//   bar count and the server note; a click on the chart closes an open menu)
// - [2026-11-30] type=feat (Index window: drawing tools (user 2026-11-30) - the chart window's 선택 / 수평선 / 추세선 / 지우기. Lines are
//   kept per card (opts.idxDraw[index code | nq | nqf]) and shown on every bar size)
// - [2026-11-30] type=feat (Index window: chart style select (user 2026-11-30) - 캔들 / OHLC 바 / 라인, the chart window's choice, kept
//   with the window (opts.idxStyle), candles at first)
// - [2026-11-30] type=feat (Index window: 매수/매도 신호 and 선 이름 in the 지표 menu (user 2026-11-30) - the chart window's options,
//   on at first, kept with the window (opts.idxSig / idxTags))
// - [2026-11-30] type=feat (Index window: 기간 설정 (user 2026-11-30) - the chart window's period dialog (볼린저 / RSI / MACD / 일목 ...
//   periods, RSI / ADX method), from a toolbar button and the 지표 menu. Kept with the window (opts.idxParams), HTS defaults at first)
// - [2026-11-30] type=feat (Index window: a 지표 ▾ menu (user 2026-11-30) - the chart window's indicator list (overlays and 보조지표
//   panes such as MACD / RSI / 스토캐스틱, volume on / off) without VWAP / 투자자 누적; panes can be resized and closed. Kept with the
//   window (opts.idxInd / idxVol / idxPaneH); a window from before keeps 이동평균 + 일목 (or 이동평균 only when 일목 was turned off))
// - [2026-11-30] type=feat (Index window: 일목균형표 on the chart with the moving averages (user 2026-11-30), a 일목 check box turns it
//   off (opts.idxIchi))
// - [2026-11-30] type=feat (Index window: one bar choice for every card (user 2026-11-30) - 분 (1 - 60 분) / 일 / 주 / 월 / 년. Before,
//   KOSPI / KOSDAQ / KOSPI200 showed day bars only and the two Nasdaq cards 1-minute bars only. Kept with the window (opts.idxKind /
//   idxN, minutes at first). The 5 / 15 / 30-minute returns still come from 1-minute bars)
// - [2026-11-26] type=feat (Index window: a 나스닥100 선물 card - the real E-Mini Nasdaq 100 futures index KIS serves in 해외지수
//   (user 2026-11-26: the mobile app shows it), about 10 minutes delayed: value, day change, 5 / 15 / 30-minute change, 1-minute chart
//   and the time of the newest bar. The ETF card stays as the realtime stand-in)
// - [2026-11-26] type=feat (Index window: a 나스닥100 (ETF) card - TIGER 미국나스닥100 (133690) as the stand-in for E-mini Nasdaq 100
//   futures, whose KIS feed needs a paid CME subscription (user 2026-11-26). Price, day change, 5 / 15 / 30-minute change, its 1-minute
//   chart and a note that says what it is and what it is not. Display only)
// - [2026-11-26] type=feat (News window: symbol box + name in a header row, the same as every other symbol window (user 2026-11-26))
// - [2026-11-06] type=feat (List windows: watchlist (add with the symbol search, remove, move up / down, up to 60 codes polled every 3 s with
//   the multi-symbol price TR - 30 codes per call), rankings (volume / amount / rise / fall / market cap, all / KOSPI / KOSDAQ, every 10 s),
//   indices (KOSPI / KOSDAQ / KOSPI200 with advancers / decliners and a daily chart), news titles of the symbol (every 60 s). A click on a
//   row sends the code to the windows of the same link colour; a double click opens a chart)
// - [2026-11-06] type=feat (Watchlist manager: groups as tabs (add, rename by double click, delete) shared by every watchlist window and
//   kept in their own storage; add / delete / move up-down / drag to reorder; keys Delete, Enter, arrows, Alt+arrows. Double click or
//   Enter shows the code in every open symbol window (any link colour). WatchStar: the star button of the chart / current price windows)
// - [2026-11-12] type=feat (NXT mark on watchlist and ranking rows; the watchlist toolbar says NXT prices are shown outside KRX hours)
// - [2026-11-30] type=feat (user 2026-11-30: '구성 적용' in the group tools of the bot's tabs - the date tab and Select / EdgeAI / VWAP -
//   runs the bot's target composition apply (same as the control tab, confirmed in a native dialog, effective after an r003 restart);
//   then restarts r003 when it runs (user 2026-11-30, same run mode / profile, the main process confirms a live restart))
// - [2026-11-19] type=feat (Watchlist '폴더' button opens the watchlist folder (picks files there become MMDD tabs); tabs made from a
//   picks file name it in their hover title)
// - [2026-11-20] type=feat (Watchlist rows: one click shows the symbol in every open symbol window (was a double click; a click only
//   selected the row / sent it to the same link colour) - user 2026-11-20)
// - [2026-11-20] type=fix (drop-downs inside the window (지표 / 기간 설정 / 관심종목 ☆) float over the app (FloatPop) and open toward the
//   side with room instead of being cut off at the window edge)

// - [2026-11-20] type=fix (☆ group menu closes on a click outside it or Esc)
// - [2026-11-20] type=feat (Watchlist (user 2026-11-20): group tabs can be dragged to a new order; 자동 보기 - the group's symbols are shown
//   in every open symbol window one after another every N s (3 - 600, kept per PC), the current row framed by a thin line; only one
//   auto view runs - starting it here stops the timeline's and the other way round (AUTO_VIEW_EVENT))
// - [2026-11-23] type=feat (Watchlist rows: right-click menu (components/WatchMenu) - open windows, copy / move to another tab, delete)
// - [2026-11-23] type=feat (Watchlist 항목 menu (user 2026-11-23): which columns the list shows - 종목코드, 대비, 등락률, 거래량, 거래대금,
//   시가, 고가, 저가, 매도호가, 매수호가 (시가 and the two quotes are off at first = the columns so far). Kept with the window
//   (opts.cols); the name and the price are always shown)
// - [2026-11-23] type=feat (Watchlist: a click on a column title sorts the list (user 2026-11-23) - high to low, again low to high,
//   a third click back to the registered order; names sort A to Z first. Kept with the window (opts.sortKey / sortDir; nothing
//   chosen yet = change rate high to low since 2026-11-24 (listSortOf), the registered order is kept as sortKey null). While
//   sorted, the order shown is the one 자동 보기 and the arrow keys follow, and reordering (drag, ↑ ↓, Alt+arrows) is off - the
//   registered order is not changed by a sort. Symbols without a value yet stay last)
// - [2026-11-23] type=feat (Watchlist: sort by 종목코드 too (the 코드 label in the 종목 column title); a bell marks the symbols that raised
//   a rebound alert today - a click shows that alert again (components/AlarmMark))
import { useEffect, useMemo, useRef, useState } from 'react';
import { LINK_COLORS, newGroupId, useStore, WATCH_MAX, type Win } from '../store';
import { useCall, useOutsideClose, useSymbol } from '../hooks';
import { AUTO_MAX_SEC, AUTO_MIN_SEC, autoViewMayResume, autoViewStarted, clampSec, nextCode, onAutoViewStarted } from '../../../bot/renderer/src/components/AutoView';

const WATCH_AUTO_KEY = 'autobothtsh.watchAuto';
interface WatchAutoCfg {
  on: boolean;
  sec: number;
}
function loadWatchAuto(): WatchAutoCfg {
  try {
    const v = JSON.parse(localStorage.getItem(WATCH_AUTO_KEY) || '{}') as Partial<WatchAutoCfg>;
    return { on: v.on === true, sec: clampSec(v.sec) };
  } catch {
    return { on: false, sec: 10 };
  }
}
import { SymbolSearch } from '../components/SymbolSearch';
import { NxtTag } from '../components/NxtTag';
import { FloatPop } from '../components/FloatPop';
import { WatchMenu, type MenuAt } from '../components/WatchMenu';
import { AlarmMark, useTodayAlerts } from '../components/AlarmMark';
import { nextWatchSort, sortWatch, WATCH_COL_LABEL, WATCH_COLS, watchSortOf, type WatchCol, type WatchSort, type WatchSortKey } from '../watchSort';
import { PriceChart } from '../components/PriceChart';
import type { Quote, RankRow, WatchRow } from '../../../shared/kis';
import type { AmountDay, ExpIndex, FundsDay, ViList, KFutQuote, ChartRes, IndexQuote, InvestorDay, NewsRow, NqFutures, ProgramDay, ProgramMinute, RankReq, RankType, SectorRow, SectorReturn, Breadth } from '../../../shared/market';
import { expPhase, FX_USD, HIGHLOW_CAP, VI_CAP, INDEX_INV_MARKET, INDEXES, K200F, NQ_FUTURES, NQ_PROXY, retOverMinutes } from '../../../shared/market';
import { fmtInt, fmtKrwBig, fmtNum, fmtPct, signOf, upDown } from '../lib';
import { MIN_SIZES, type ChartKind } from '../../../shared/price';
import { INV_MONTHS, INV_MONTHS_LABEL, MARKET_PANES, RECORD_PANES, normalizeParams, OSCILLATORS, OVERLAYS, type IndicatorKey, type IndicatorParams, type InvMonths } from '../../../shared/indicators';
import { IndicatorToggles } from '../components/IndicatorToggles';
import { ParamsDialog } from '../components/ParamsDialog';
import { MovableHead, useCols, type ColDef } from '../components/MovableHead';

export { WATCH_COL_LABEL, WATCH_COLS, type WatchCol } from '../watchSort';
export const WATCH_COLS_DEFAULT: ('code' | WatchCol)[] = ['code', 'change', 'changePct', 'volume', 'amount', 'high', 'low'];
/** the saved choice (unknown names dropped, table order kept); the default when nothing was saved */
export function watchColsOf(v: unknown): ('code' | WatchCol)[] {
  if (!Array.isArray(v)) return WATCH_COLS_DEFAULT;
  return WATCH_COLS.filter((c) => v.includes(c));
}

export { nextWatchSort, sortWatch, watchSortOf, type WatchSort, type WatchSortKey } from '../watchSort';

/** [2026-11-24] the list window's sort: nothing chosen yet = change rate, high to low (user 2026-11-24); the registered order
 *  (third click on a column title) is kept as sortKey null */
export const LIST_SORT_DEFAULT: WatchSort = { key: 'changePct', dir: -1 };
export function listSortOf(opts: Record<string, unknown>): WatchSort | null {
  if (opts.sortKey === undefined) return LIST_SORT_DEFAULT;
  return watchSortOf(opts.sortKey, opts.sortDir);
}

function useRowActions(win: Win) {
  const { setCode, open } = useStore.getState();
  return {
    // [2026-11-29] a row picked in the ranking list is shown by every symbol window, like the watchlists (user)
    pick: (code: string) => useStore.getState().setCodeAll(code),
    openChart: (code: string) => open('chart', { code, link: win.link }),
  };
}

function LinkHint({ win }: { win: Win }) {
  return win.link ? (
    <span className="muted small">
      <i className="dot" style={{ background: LINK_COLORS[win.link] }} /> 클릭 → 같은 색 창에 표시 · 더블클릭 → 차트
    </span>
  ) : (
    <span className="muted small">제목의 색 점으로 연결 그룹을 고르면 클릭한 종목이 그 그룹 창에 표시됩니다 · 더블클릭 → 차트</span>
  );
}

/** [2026-12-22] a watchlist row without a quote yet: the name from the symbol master (the code when the master has none) */
function MasterName({ code }: { code: string }) {
  return <>{useSymbol(code)?.name || code}</>;
}

/** watchlist manager: groups (tabs) shared by every watchlist window; click = link colour, double click = every open window */
export function WatchWindow({ win }: { win: Win }) {
  const setOpts = useStore((s) => s.setOpts);
  const groups = useStore((s) => s.watch);
  const setWatch = useStore((s) => s.setWatch);
  const setCodeAll = useStore((s) => s.setCodeAll);
  const group = groups.find((g) => g.id === win.opts.group) || groups[0];
  const codes = group?.codes || [];
  const r = useCall<WatchRow[]>('multi', [codes], 3000, codes.length > 0);
  const act = useRowActions(win);
  const [sel, setSel] = useState<string | null>(null);
  const [rename, setRename] = useState<string | null>(null);
  const [dragFrom, setDragFrom] = useState<string | null>(null);
  const [dragTab, setDragTab] = useState<string | null>(null);
  const [menu, setMenu] = useState<MenuAt | null>(null);
  const alerts = useTodayAlerts();
  const picked = useMemo(() => watchColsOf(win.opts.cols), [win.opts.cols]);
  const showCode = picked.includes('code');
  const cols = picked.filter((k): k is WatchCol => k !== 'code');
  const [colsOpen, setColsOpen] = useState(false);
  const colsRef = useOutsideClose<HTMLSpanElement>(colsOpen, () => setColsOpen(false));
  const toggleCol = (k: 'code' | WatchCol) => setOpts(win.id, { cols: WATCH_COLS.filter((c) => (c === k ? !picked.includes(c) : picked.includes(c))) });
  // [2026-11-20] 자동 보기
  const [auto, setAuto] = useState<WatchAutoCfg>(loadWatchAuto);
  const [secText, setSecText] = useState(String(auto.sec));
  const saveAuto = (p: Partial<WatchAutoCfg>) => {
    setAuto((cur) => {
      const next = { ...cur, ...p };
      try {
        localStorage.setItem(WATCH_AUTO_KEY, JSON.stringify(next));
      } catch {
        /* storage unavailable */
      }
      return next;
    });
    if (p.on) autoViewStarted('watch');
  };
  useEffect(() => onAutoViewStarted('watch', () => saveAuto({ on: false })), []); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    if (auto.on && !autoViewMayResume('watch')) saveAuto({ on: false });
  }, []); // eslint-disable-line react-hooks/exhaustive-deps
  const codesKey = codes.join(',');
  const shownRef = useRef<string[]>(codes);
  useEffect(() => {
    if (!auto.on || !codes.length) return;
    // the first step at once when nothing of this group is selected, then one step per interval (a click restarts the interval)
    const step = () => {
      const n = nextCode(shownRef.current, sel);
      if (n) (setSel(n), setCodeAll(n));
    };
    if (!sel || !codes.includes(sel)) {
      step();
      return;
    }
    const t = setTimeout(step, auto.sec * 1000);
    return () => clearTimeout(t);
  }, [auto.on, auto.sec, sel, codesKey]); // eslint-disable-line react-hooks/exhaustive-deps
  // keep the shown row in view
  const curRow = useRef<HTMLTableRowElement | null>(null);
  useEffect(() => {
    if (auto.on) curRow.current?.scrollIntoView({ block: 'nearest' });
  }, [auto.on, sel]);
  const moveGroup = (from: string, toId: string) => {
    const a = groups.findIndex((g) => g.id === from);
    const b = groups.findIndex((g) => g.id === toId);
    if (a < 0 || b < 0 || a === b) return;
    const next = groups.slice();
    const [g] = next.splice(a, 1);
    next.splice(b, 0, g);
    setWatch(next);
  };
  const byCode = useMemo(() => new Map((r.data || []).map((x) => [x.code, x])), [r.data]);
  // [2026-12-22] (user: 관심목록 - every row "-" with the code as its name, no error) the state of the quotes is said: still loading,
  // late (no answer for 20 s - the next poll asks again), or symbols the answer did not hold
  const [clock, setClock] = useState(Date.now());
  useEffect(() => {
    const id = window.setInterval(() => setClock(Date.now()), 5000);
    return () => window.clearInterval(id);
  }, []);
  const missing = r.data ? codes.filter((c) => !byCode.has(c)).length : 0;
  const quoteNote = !codes.length || r.error
    ? ''
    : !r.data
      ? '시세 불러오는 중…'
      : r.at && clock - r.at > 20_000
        ? `시세 갱신 지연 - 마지막 ${new Date(r.at).toLocaleTimeString('ko-KR', { hour12: false })}`
        : missing
          ? `시세 없는 종목 ${missing}개 (KIS 응답에 없음)`
          : '';
  const sort = listSortOf(win.opts);
  const shown = useMemo(() => sortWatch(codes, byCode, sort), [codes, byCode, sort?.key, sort?.dir]); // eslint-disable-line react-hooks/exhaustive-deps
  shownRef.current = shown;
  const sortBy = (key: WatchSortKey) => {
    const n = nextWatchSort(sort, key);
    setOpts(win.id, { sortKey: n?.key ?? null, sortDir: n?.dir ?? null });
  };
  const sortMark = (key: WatchSortKey) => (sort?.key === key ? (sort.dir === 1 ? ' ▲' : ' ▼') : '');
  // [2026-12-08] (user 2026-12-08) columns move / resize / hide (opts.wcols / opts.ww / opts.wcolsHide); the 칼럼 picker still chooses
  // which value columns exist
  const wall = ['name', 'price', ...cols] as ('name' | 'price' | WatchCol)[];
  const wcols = {
    name: {
      name: '종목',
      label: (
        <>
          <span className="sortable" onClick={() => sortBy('name')} title="종목명으로 정렬 (가나다순 → 역순 → 등록순)">
            종목{sortMark('name')}
          </span>
          <span className="sortable th-sub" onClick={() => sortBy('code')} title="종목코드로 정렬 (오름차순 → 내림차순 → 등록순)">
            코드{sortMark('code')}
          </span>
        </>
      ),
    },
    price: { label: <>현재가{sortMark('price')}</>, name: '현재가', num: true, onClick: () => sortBy('price') },
    ...Object.fromEntries(cols.map((k) => [k, { label: <>{WATCH_COL_LABEL[k]}{sortMark(k)}</>, name: WATCH_COL_LABEL[k], num: true, onClick: () => sortBy(k) }])),
  } as Record<'name' | 'price' | WatchCol, ColDef>;
  const wshown = useCols(win, 'wcols', wall).shown;

  const [applying, setApplying] = useState(false);
  const applyTargets = async () => {
    if (applying || !window.api?.targetsApply) return;
    setApplying(true);
    try {
      const res = await window.api.targetsApply();
      if (res.cancelled) return;
      if (!res.ok) return void window.alert(`구성을 적용하지 못했습니다: ${res.error || '알 수 없는 오류'}`);
      void useStore.getState().syncR004();
      // [2026-11-30] (user 2026-11-30) r003 restart after the apply: the main process offers it itself (only when r003 runs - a bot
      // stopped on purpose is never started) - [2026-12-01 Codex review] this button only reports it, a second restart here raced it
      const rr = res.r003Restart;
      window.alert(
        rr === 'started'
          ? '구성을 적용하고 r003 을 재시작했습니다 - 새 감시목록과 매매 방식별 대상으로 실행 중입니다.'
          : rr === 'failed'
            ? `구성은 적용했지만 r003 재시작에 실패했습니다: ${res.r003RestartError || '알 수 없는 오류'}\n봇 제어 탭에서 재시작하세요.`
          : rr === 'unknown'
            ? `구성을 적용했습니다. r003 상태를 읽지 못해 재시작하지 않았습니다${res.r003RestartError ? ` (${res.r003RestartError})` : ''} - 봇 제어 탭에서 확인하세요.`
          : rr === 'unconfirmed' // [2026-12-13] (Codex 20th re-review) the restart sent, the status after it not read
            ? '구성을 적용하고 r003 재시작 요청을 보냈지만 상태로 실행을 확인하지 못했습니다 - 봇 제어 탭에서 확인하세요.'
          : rr === 'not_running'
            ? '구성을 적용했습니다 - 봇 감시목록과 매매 방식별 대상을 저장했습니다.\nr003 이 실행 중이 아니라 재시작하지 않았습니다 (다음 실행 때 반영).'
            : rr === 'busy'
              ? '구성을 적용했습니다. 다른 봇 작업이 진행 중이라 r003 재시작을 묻지 않았습니다 - 봇 제어 탭에서 재시작하면 반영됩니다.'
              : '구성을 적용했습니다. r003 재시작은 하지 않았습니다 - 봇 제어 탭에서 재시작하면 반영됩니다.',
      );
    } finally {
      setApplying(false);
    }
  };
  const saveCodes = (c: string[]) => group && setWatch(groups.map((g) => (g.id === group.id ? { ...g, codes: c } : g)));
  const pickGroup = (id: string) => (setOpts(win.id, { group: id }), setSel(null));
  const addGroup = () => {
    const id = newGroupId();
    let n = groups.length + 1;
    while (groups.some((g) => g.name === `관심 ${n}`)) n++;
    setWatch([...groups, { id, name: `관심 ${n}`, codes: [] }]);
    pickGroup(id);
  };
  const delGroup = () => {
    if (!group || groups.length < 2) return;
    if (!window.confirm(`'${group.name}' 그룹(${codes.length}종목)을 삭제할까요?`)) return;
    setWatch(groups.filter((g) => g.id !== group.id));
    pickGroup(groups.find((g) => g.id !== group.id)!.id);
  };
  const doRename = () => {
    const name = (rename || '').trim();
    if (group && name) setWatch(groups.map((g) => (g.id === group.id ? { ...g, name: name.slice(0, 20) } : g)));
    setRename(null);
  };
  const move = (code: string, to: number) => {
    const i = codes.indexOf(code);
    if (i < 0 || to < 0 || to >= codes.length || to === i) return;
    const c = codes.slice();
    c.splice(i, 1);
    c.splice(to, 0, code);
    saveCodes(c);
  };
  const remove = (code: string) => {
    const i = codes.indexOf(code);
    saveCodes(codes.filter((c) => c !== code));
    setSel(codes[i + 1] || codes[i - 1] || null);
  };
  const onKey = (e: React.KeyboardEvent) => {
    if (!sel) return;
    const i = shown.indexOf(sel);
    if (e.key === 'Delete') remove(sel);
    else if (e.key === 'Enter') setCodeAll(sel);
    else if (e.key === 'ArrowUp' || e.key === 'ArrowDown') {
      e.preventDefault();
      const j = i + (e.key === 'ArrowUp' ? -1 : 1);
      if (e.altKey) !sort && move(sel, j);
      else if (shown[j]) (setSel(shown[j]), act.pick(shown[j]));
    }
  };

  return (
    <div className="list-win watch-win" tabIndex={0} onKeyDown={onKey}>
      <div className="watch-groups">
        {/* [2026-12-04] (user 2026-12-04) the group tabs use the common segment look (.seg) */}
        <span className="seg watch-seg">
        {groups.map((g) =>
          rename !== null && g.id === group?.id ? (
            <input key={g.id} autoFocus className="watch-rename" value={rename} maxLength={20} onChange={(e) => setRename(e.target.value)} onBlur={doRename} onKeyDown={(e) => (e.stopPropagation(), e.key === 'Enter' ? doRename() : e.key === 'Escape' && setRename(null))} />
          ) : (
            <button
              key={g.id}
              className={`watch-tab ${g.id === group?.id ? 'on' : ''} ${dragTab && dragTab !== g.id ? 'drop-ok' : ''}`}
              draggable
              onDragStart={(e) => (setDragTab(g.id), (e.dataTransfer.effectAllowed = 'move'))}
              onDragOver={(e) => dragTab && e.preventDefault()}
              onDrop={(e) => (e.preventDefault(), dragTab && moveGroup(dragTab, g.id), setDragTab(null))}
              onDragEnd={() => setDragTab(null)}
              onClick={() => pickGroup(g.id)} onDoubleClick={() => (pickGroup(g.id), setRename(g.name))} title={g.src ? `${g.src} 에서 자동 등록 (파일이 바뀌면 다시 반영) · 더블클릭: 이름 바꾸기 · 끌어서 순서 변경` : '더블클릭: 이름 바꾸기 · 끌어서 순서 변경'}>
              {g.name} <small>{g.codes.length}</small>
            </button>
          ),
        )}
        </span>
        <button className="mini" onClick={addGroup} title="새 관심 그룹">
          +
        </button>
        <span className="watch-gtools">
          <button className="mini" onClick={() => group && setRename(group.name)} title="그룹 이름 바꾸기">
            이름
          </button>
          <button className="mini" onClick={delGroup} disabled={groups.length < 2} title="그룹 삭제">
            그룹 삭제
          </button>
          <button
            className="mini"
            onClick={() => void window.hts.watchOpenDir().then(() => useStore.getState().syncPicks())}
            title="관심종목 폴더 열기 - 이 폴더에 YYYYMMDD_picks.txt (한 줄에 '종목코드,종목명') 를 넣으면 MMDD 탭이 자동으로 생깁니다 (30초마다 확인)"
          >
            폴더
          </button>
          {/* [2026-11-30] (user 2026-11-30) the tabs the bot made (the date tab, Select / EdgeAI / VWAP): apply the target composition
              from here - the same action as 구성 적용 of the bot control tab (native confirmation in the main process) */}
          {group?.src && /^(r004:|sel:)/.test(group.src) && !!window.api && (
            <button className="mini" disabled={applying} onClick={() => void applyTargets()} title="봇 감시목록과 매매 방식별 대상(규칙 = Select, VWAP, Edge AI)을 지금 선별 + 항상 포함 / 제외로 저장하고, r003 이 실행 중이면 재시작해 바로 반영합니다 (각각 확인 창)">
              {applying ? '적용 중…' : '구성 적용'}
            </button>
          )}
        </span>
      </div>
      <div className="win-tb">
        <SymbolSearch compact placeholder="종목 추가" onPick={(c) => !codes.includes(c) && codes.length < WATCH_MAX && saveCodes([...codes, c])} />
        <button className="mini" disabled={!sel || !!sort} onClick={() => sel && move(sel, codes.indexOf(sel) - 1)} title={sort ? '정렬 중에는 순서를 바꿀 수 없습니다 (열 제목을 다시 눌러 등록순으로)' : '위로 (Alt+↑)'}>
          ↑
        </button>
        <button className="mini" disabled={!sel || !!sort} onClick={() => sel && move(sel, codes.indexOf(sel) + 1)} title={sort ? '정렬 중에는 순서를 바꿀 수 없습니다 (열 제목을 다시 눌러 등록순으로)' : '아래로 (Alt+↓)'}>
          ↓
        </button>
        <button className="mini" disabled={!sel} onClick={() => sel && remove(sel)} title="삭제 (Delete)">
          삭제
        </button>
        <span className="dropdown" ref={colsRef} onKeyDown={(e) => e.stopPropagation()}>
          <button className="mini" onClick={() => setColsOpen((o) => !o)} title="목록에 표시할 항목 (종목명과 현재가는 항상 표시)">
            항목 ({picked.length}/{WATCH_COLS.length}) ▾
          </button>
          {colsOpen && (
            <FloatPop className="dd-menu" onMouseDown={(e) => e.stopPropagation()}>
              {WATCH_COLS.map((k) => (
                <label key={k} className="check dd-check">
                  <input type="checkbox" checked={picked.includes(k)} onChange={() => toggleCol(k)} /> {WATCH_COL_LABEL[k]}
                </label>
              ))}
              <button type="button" onClick={() => setOpts(win.id, { cols: WATCH_COLS_DEFAULT })}>
                기본값으로
              </button>
            </FloatPop>
          )}
        </span>
        <span className="muted small" title="NXT 표시 종목은 KRX 장이 닫힌 시간(09:00 이전, 15:40 이후)에 NXT 시세로 표시합니다">
          {codes.length}/{WATCH_MAX}종목 · 3초마다 · 장외 시간은 NXT 시세
        </span>
        <span className="watch-auto" title={`이 그룹 종목을 ${auto.sec}초마다 차례로 열린 종목 창에 표시 (종목을 누르면 그 종목부터 이어감). 타임라인 자동 보기와 동시에 실행되지 않습니다`}>
          <label className="check">
            <input type="checkbox" checked={auto.on} onChange={(e) => saveAuto({ on: e.target.checked })} /> 자동 보기
          </label>
          <input
            className="auto-sec"
            type="number"
            min={AUTO_MIN_SEC}
            max={AUTO_MAX_SEC}
            value={secText}
            onChange={(e) => setSecText(e.target.value)}
            onBlur={() => (saveAuto({ sec: clampSec(secText) }), setSecText(String(clampSec(secText))))}
            onKeyDown={(e) => (e.stopPropagation(), e.key === 'Enter' && (e.currentTarget as HTMLInputElement).blur())}
          />
          초{auto.on && codes.length ? ` · ${sel && shown.includes(sel) ? shown.indexOf(sel) + 1 : '-'}/${codes.length}` : ''}
        </span>
        <span className="muted small watch-hint">클릭·Enter → 열린 창 모두 · {sort ? '열 제목 → 정렬 (세 번째 클릭: 등록순)' : '끌어서 순서 변경 · 열 제목 → 정렬'} · 우클릭 → 메뉴</span>
      </div>
      {r.error && <p className="err">{r.error}</p>}
      {quoteNote && <p className="muted small watch-note">{quoteNote}</p>}
      <div className="tab-scroll">
        <table className="grid hover q-cols">
          <MovableHead win={win} cols={wcols} all={wall} oKey="wcols" wKey="ww" />
          <tbody>
            {shown.map((c) => {
              const x = byCode.get(c);
              const s = x ? Math.sign(x.change) : 0;
              return (
                <tr
                  key={c}
                  ref={auto.on && sel === c ? curRow : undefined}
                  className={`${sel === c ? 'sel' : ''} ${auto.on && sel === c ? 'auto-cur' : ''} ${dragFrom && dragFrom !== c ? 'drop-ok' : ''}`}
                  draggable={!sort}
                  onDragStart={(e) => (setDragFrom(c), (e.dataTransfer.effectAllowed = 'move'))}
                  onDragOver={(e) => dragFrom && e.preventDefault()}
                  onDrop={(e) => (e.preventDefault(), dragFrom && move(dragFrom, codes.indexOf(c)), setDragFrom(null))}
                  onDragEnd={() => setDragFrom(null)}
                  onClick={() => (setSel(c), setCodeAll(c))}
                  onContextMenu={(e) => (e.preventDefault(), setSel(c), setMenu({ code: c, name: x?.name || '', x: e.clientX, y: e.clientY }))}
                >
                  {wshown.map((k) =>
                    k === 'name' ? (
                      <td key={k}>
                        <b>{x?.name || <MasterName code={c} />}</b> {showCode && <span className="mono muted small">{c}</span>} <NxtTag code={c} /> <AlarmMark alerts={alerts.get(c)} />
                      </td>
                    ) : k === 'price' ? (
                      <td key={k} className={`num ${upDown(s)}`}>{fmtInt(x?.price)}</td>
                    ) : (
                      <td key={k} className={`num ${k === 'change' || k === 'changePct' ? upDown(s) : ''}`}>
                        {k === 'changePct' ? fmtPct(x?.changePct) : k === 'amount' ? fmtKrwBig(x?.amount) : fmtInt(x?.[k])}
                      </td>
                    ),
                  )}
                </tr>
              );
            })}
            {!codes.length && (
              <tr>
                <td colSpan={wshown.length} className="muted center">
                  위 검색칸에서 종목을 추가하세요.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
      {menu && group && <WatchMenu at={menu} groupId={group.id} link={win.link} onClose={() => setMenu(null)} onRemoved={(c) => sel === c && setSel(null)} />}
    </div>
  );
}

/** ☆ button: add / remove a code in the watchlist groups */
export function WatchStar({ code }: { code: string }) {
  const groups = useStore((s) => s.watch);
  const toggle = useStore((s) => s.toggleWatch);
  const [open, setOpen] = useState(false);
  const ref = useOutsideClose<HTMLSpanElement>(open, () => setOpen(false));
  const inAny = groups.some((g) => g.codes.includes(code));
  return (
    <span className="dropdown" ref={ref} onMouseLeave={() => setOpen(false)}>
      <button className={`mini star ${inAny ? 'in' : ''}`} onClick={() => setOpen(!open)} title="관심종목 그룹에 추가 / 빼기">
        {inAny ? '★' : '☆'}
      </button>
      {open && (
        <FloatPop className="dd-menu" onMouseDown={(e) => e.stopPropagation()}>
          {groups.map((g) => (
            <label key={g.id} className="check dd-check">
              <input type="checkbox" checked={g.codes.includes(code)} disabled={!g.codes.includes(code) && g.codes.length >= WATCH_MAX} onChange={() => toggle(g.id, code)} /> {g.name}
            </label>
          ))}
        </FloatPop>
      )}
    </span>
  );
}


const RANK_TABS: [RankType, string][] = [
  ['volume', '거래량'],
  ['amount', '거래대금'],
  ['rise', '상승률'],
  ['fall', '하락률'],
  ['cap', '시가총액'],
];

// [2026-12-08] (user 2026-12-08) rank columns move / resize / hide (opts.rcols / opts.rw / opts.rcolsHide)
type RCol = 'rank' | 'name' | 'price' | 'pct' | 'vol' | 'extra';
const RCOL_ORDER: RCol[] = ['rank', 'name', 'price', 'pct', 'vol', 'extra'];

export function RankWindow({ win }: { win: Win }) {
  const setOpts = useStore((s) => s.setOpts);
  const type = (win.opts.type as RankType) || 'volume';
  const market = (win.opts.market as RankReq['market']) || '0000';
  const r = useCall<RankRow[]>('rank', [{ type, market }], 10000);
  const act = useRowActions(win);
  const rcols: Record<RCol, ColDef> = {
    rank: { label: '순위', num: true },
    name: { label: '종목' },
    price: { label: '현재가', num: true },
    pct: { label: '등락률', num: true },
    vol: { label: '거래량', num: true },
    extra: { label: type === 'cap' ? '시가총액' : type === 'volume' || type === 'amount' ? '거래증가율' : '거래대금', name: '시가총액 / 거래증가율 / 거래대금', num: true },
  };
  const rshown = useCols<RCol>(win, 'rcols', RCOL_ORDER).shown;
  return (
    <div className="list-win">
      <div className="win-tb">
        <span className="seg">
          {RANK_TABS.map(([k, l]) => (
            <button key={k} className={type === k ? 'on' : ''} onClick={() => setOpts(win.id, { type: k })}>
              {l}
            </button>
          ))}
        </span>
        <select value={market} onChange={(e) => setOpts(win.id, { market: e.target.value })}>
          <option value="0000">전체</option>
          <option value="0001">코스피</option>
          <option value="1001">코스닥</option>
        </select>
        <span className="muted small">10초마다</span>
        <LinkHint win={win} />
      </div>
      {r.error && <p className="err">{r.error}</p>}
      <div className="tab-scroll">
        <table className="grid hover q-cols">
          <MovableHead win={win} cols={rcols} all={RCOL_ORDER} oKey="rcols" wKey="rw" fit="rank" />
          <tbody>
            {(r.data || []).map((x) => {
              const s = Math.sign(x.change);
              return (
                <tr key={x.code} onClick={() => act.pick(x.code)} onDoubleClick={() => act.openChart(x.code)}>
                  {rshown.map((k) => {
                    switch (k) {
                      case 'rank':
                        return <td key={k} className="num">{x.rank}</td>;
                      case 'name':
                        return (
                          <td key={k}>
                            <b>{x.name}</b> <span className="mono muted small">{x.code}</span> <NxtTag code={x.code} />
                          </td>
                        );
                      case 'price':
                        return <td key={k} className={`num ${upDown(s)}`}>{fmtInt(x.price)}</td>;
                      case 'pct':
                        return <td key={k} className={`num ${upDown(s)}`}>{fmtPct(x.changePct)}</td>;
                      case 'vol':
                        return <td key={k} className="num">{fmtInt(x.volume)}</td>;
                      default:
                        return (
                          <td key={k} className="num">
                            {type === 'cap' ? fmtKrwBig((x.extra || 0) * 1e8) : type === 'volume' || type === 'amount' ? (x.extra !== undefined ? `${fmtNum(x.extra)}%` : '-') : fmtKrwBig(x.amount)}
                          </td>
                        );
                    }
                  })}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function IndexCard({ code, on, onPick }: { code: string; on: boolean; onPick: () => void }) {
  const r = useCall<IndexQuote>('index', [code], 10000);
  // [2026-11-30] 예상지수 during the auctions (asked only then)
  const auction = !!expPhase(new Date(Date.now() + 9 * 3600_000).toISOString().slice(11, 16).replace(':', '')) && code in INDEX_INV_MARKET;
  const ex = useCall<ExpIndex | null>('expIndex', [code], 10000, auction).data;
  const x = r.data;
  const s = x ? signOf(x.sign, x.change) : 0;
  return (
    <button className={`idx-card ${on ? 'sel' : ''}`} onClick={onPick}>
      <span>{INDEXES.find((i) => i.code === code)?.name}</span>
      <b className={upDown(s)}>{x ? fmtNum(x.value) : '-'}</b>
      <small className={upDown(s)}>
        {x ? `${fmtNum(x.change)} ${fmtPct(x.changePct)}` : r.error || '…'}
      </small>
      {auction && ex && (
        <small className="idx-exp" title={`${ex.phase === 'open' ? '장 시작 전' : '장 마감'} 동시호가 예상지수 - 상승 ${ex.up} · 하락 ${ex.down} · 보합 ${ex.flat}`}>
          예상 {fmtNum(ex.value)} {fmtPct(ex.changePct)}
        </small>
      )}
      {x?.up !== undefined && x.up + (x.down ?? 0) + (x.flat ?? 0) > 0 && (
        <small className="muted">
          <span className="up">▲{fmtInt(x.up)}</span> <span className="down">▼{fmtInt(x.down)}</span> ={fmtInt(x.flat)}
        </small>
      )}
    </button>
  );
}

/** [2026-11-26] the Nasdaq-100 stand-in (an ETF quote, not the futures) */
function ProxyCard({ on, onPick }: { on: boolean; onPick: () => void }) {
  const r = useCall<Quote>('quote', [NQ_PROXY.code], 10000);
  const x = r.data;
  const s = x ? signOf(x.sign, x.change) : 0;
  return (
    <button className={`idx-card ${on ? 'sel' : ''}`} onClick={onPick} title={`${NQ_PROXY.full} (${NQ_PROXY.code}) - E-mini 나스닥100 선물 대용, 선물 시세가 아닙니다`}>
      <span>{NQ_PROXY.name}</span>
      <b className={upDown(s)}>{x ? fmtInt(x.price) : '-'}</b>
      <small className={upDown(s)}>{x ? `${fmtInt(x.change)} ${fmtPct(x.changePct)}` : r.error || '…'}</small>
      <small className="muted">선물 대용 · 원화</small>
    </button>
  );
}

const PROXY_SEL = 'nq';
const FUT_SEL = 'nqf';
/** [2026-11-30] KOSPI200 futures / USD-KRW cards */
const KF_SEL = 'kf';
const FX_SEL = 'fx';
/** [2026-11-30] what the 비교 select can draw over the chart: key -> chart code */
/** [2026-11-30] every card key of the index window (alerts / 분할) */
const CARD_KEYS = [...INDEXES.map((i) => i.code), KF_SEL, FUT_SEL, FX_SEL, PROXY_SEL];
function cardLabel(s: string): string {
  return INDEXES.find((i) => i.code === s)?.name ?? (s === KF_SEL ? K200F.name : s === FUT_SEL ? NQ_FUTURES.name : s === FX_SEL ? FX_USD.name : s === PROXY_SEL ? NQ_PROXY.name : s);
}
/** [2026-12-15] a chart call of this window: refresh, so the main process does not answer from its (disk) cache forever - the
 *  window polls with useCall, which does not act on `stale` as the chart window does */
export const idxChartReq = <T extends object>(req: T): T & { refresh: true } => ({ ...req, refresh: true });
/** the chart request of a card (the main chart adds the sector choice itself) */
function idxReqOf(s: string, kind: ChartKind, n: number) {
  if (s === PROXY_SEL) return idxChartReq({ code: NQ_PROXY.code, kind, n, ...(kind === 'min' ? { days: proxyDays(n) } : {}) });
  return idxChartReq({ code: s === FUT_SEL ? NQ_FUTURES.code : s === KF_SEL ? K200F.code : s === FX_SEL ? FX_USD.code : s, kind, n, index: true });
}
/** the quote call of a card and its value / change % (alerts) */
function quoteCallOf(s: string): [string, unknown[]] {
  return s === KF_SEL ? ['k200Futures', []] : s === FX_SEL ? ['fxQuote', []] : s === FUT_SEL ? ['nqFutures', []] : s === PROXY_SEL ? ['quote', [NQ_PROXY.code]] : ['index', [s]];
}
function quoteValOf(s: string, d: unknown): { value: number; pct: number } | null {
  if (!d || typeof d !== 'object') return null;
  const o = d as { value?: number; price?: number; changePct?: number };
  const value = s === PROXY_SEL ? o.price : o.value;
  return typeof value === 'number' && typeof o.changePct === 'number' ? { value, pct: o.changePct } : null;
}
const CMP_CHOICES: { k: string; label: string; code: string }[] = [
  { k: '0001', label: 'KOSPI', code: '0001' },
  { k: '1001', label: 'KOSDAQ', code: '1001' },
  { k: '2001', label: 'KOSPI200', code: '2001' },
  { k: KF_SEL, label: '코스피200 선물', code: K200F.code },
  { k: FUT_SEL, label: '나스닥100 선물', code: NQ_FUTURES.code },
  { k: FX_SEL, label: '원/달러', code: FX_USD.code },
  { k: '0503', label: 'VKOSPI', code: '0503' },
];
/** the feed is delayed: a bar up to this old still counts as current */
const FUT_MAX_AGE_MS = 30 * 60_000;

/** [2026-11-26] the real futures index (delayed) */
function FuturesCard({ f, error, on, onPick }: { f: NqFutures | null; error: string; on: boolean; onPick: () => void }) {
  const s = f ? Math.sign(f.change) : 0;
  return (
    <button className={`idx-card ${on ? 'sel' : ''}`} onClick={onPick} title={`${NQ_FUTURES.full} - KIS 해외지수 시세, 약 10분 지연`}>
      <span>{NQ_FUTURES.name}</span>
      <b className={upDown(s)}>{f ? fmtNum(f.value) : '-'}</b>
      <small className={upDown(s)}>{f ? `${fmtNum(f.change)} ${fmtPct(f.changePct)}` : error || '…'}</small>
      <small className="muted">약 10분 지연</small>
    </button>
  );
}

/** [2026-11-30] KOSPI200 futures card (front quarterly contract) */
function K200FCard({ q, error, on, onPick }: { q: KFutQuote | null; error: string; on: boolean; onPick: () => void }) {
  const s = q ? Math.sign(q.change) : 0;
  return (
    <button className={`idx-card ${on ? 'sel' : ''}`} onClick={onPick} title={q ? `${K200F.name} ${q.name} (${q.code}) - 만기 ${q.lastTradeDate}` : K200F.name}>
      <span>{K200F.name}</span>
      <b className={upDown(s)}>{q ? fmtNum(q.value) : '-'}</b>
      <small className={upDown(s)}>{q ? `${fmtNum(q.change)} ${fmtPct(q.changePct)}` : error || '…'}</small>
      {q && <small className="muted">베이시스 {q.basis > 0 ? '+' : ''}{q.basis.toFixed(2)}</small>}
    </button>
  );
}

/** [2026-11-30] USD/KRW card */
function FxCard({ q, error, on, onPick }: { q: IndexQuote | null; error: string; on: boolean; onPick: () => void }) {
  const s = q ? Math.sign(q.change) : 0;
  return (
    <button className={`idx-card ${on ? 'sel' : ''}`} onClick={onPick} title="원/달러 환율 (KIS 해외 기간별시세) - 차트는 일·주·월·년봉">
      <span>{FX_USD.name}</span>
      <b className={upDown(s)}>{q ? fmtNum(q.value) : '-'}</b>
      <small className={upDown(s)}>{q ? `${fmtNum(q.change)} ${fmtPct(q.changePct)}` : error || '…'}</small>
    </button>
  );
}

/** [2026-11-30] the index window's bar choice (user 2026-11-30) - one choice for every card */
const IDX_KINDS: [ChartKind, string][] = [
  ['min', '분'],
  ['day', '일'],
  ['week', '주'],
  ['month', '월'],
  ['year', '년'],
];
/** [2026-11-30] indicators the index window offers: everything of the chart window except VWAP (투자자 누적 since the investor round:
 *  the market's net buying for a domestic index, the ETF's own for the ETF card; none for the futures card) */
const IDX_IND_KEYS: IndicatorKey[] = [...OVERLAYS, ...OSCILLATORS].filter((k) => k !== 'vwap' && k !== 'basis');
const IDX_ALL_KEYS: IndicatorKey[] = [...OVERLAYS, ...OSCILLATORS].filter((k) => k !== 'vwap');
const IDX_IND_KEYS_FUT = IDX_IND_KEYS.filter((k) => k !== 'investor' && !MARKET_PANES.includes(k));
/** [2026-11-30] 프로그램 is a domestic market's data: not for the ETF card */
const IDX_IND_KEYS_ETF = IDX_IND_KEYS.filter((k) => !MARKET_PANES.includes(k));
/** [2026-11-30] the KOSPI200 futures card: the futures choice + 베이시스 */
const IDX_IND_KEYS_KF = [...IDX_IND_KEYS_FUT, 'basis'] as IndicatorKey[];
const IDX_INV_TITLE = '투자자 누적 순매수(억원) - 이 지수 시장 전체의 개인 / 외국인 / 기관 (KIS 시장별 투자자매매동향), 1개월·3개월·6개월·1년 중 선택 (일·주·월·년봉만)';
/** '+1,234' / '-567' (억원, whole) */
const fmtEok = (v: number) => `${v > 0 ? '+' : ''}${fmtInt(Math.round(v))}`;
/** [2026-11-30] the 업종 panel: industry sectors of the card's market - today's change (or 1주 / 1개월, round 4) as a list with bars or
 *  as a heatmap (tile size by today's traded amount, colour by the change) */
type SecPer = 'day' | 'w1' | 'm1';
const SEC_PER_LABEL: Record<SecPer, string> = { day: '오늘', w1: '1주', m1: '1개월' };
function SectorPanel(props: {
  rows: SectorRow[] | null;
  error: string;
  returns: SectorReturn[] | null;
  retError: string;
  period: SecPer;
  onPeriod: (p: SecPer) => void;
  view: 'list' | 'heat';
  onView: (v: 'list' | 'heat') => void;
  sort: 'pct' | 'code';
  onSort: (s: 'pct' | 'code') => void;
  picked: string;
  onPick: (r: SectorRow) => void;
}) {
  const { rows, error, returns, period, view, sort, picked, onPick } = props;
  const pctOf = useMemo(() => {
    const ret = new Map((returns ?? []).map((x) => [x.code, x]));
    return (r: SectorRow) => (period === 'day' ? r.changePct : (ret.get(r.code)?.[period] ?? NaN));
  }, [returns, period]);
  const list = useMemo(() => (rows ? (sort === 'pct' ? [...rows].sort((a, b) => { const ka = pctOf(a); const kb = pctOf(b); return (Number.isFinite(kb) ? kb : -Infinity) - (Number.isFinite(ka) ? ka : -Infinity) || 0; }) : rows) : []), [rows, sort, pctOf]);
  const vals = list.map(pctOf).filter((v) => Number.isFinite(v));
  const max = Math.max(0.5, ...vals.map((v) => Math.abs(v)));
  const up = vals.filter((v) => v > 0).length;
  const down = vals.filter((v) => v < 0).length;
  const totalAmt = list.reduce((a, r) => a + Math.max(0, r.amount), 0) || 1;
  const waiting = period !== 'day' && !returns;
  const tip = (r: SectorRow) => `${r.name} (${r.code}) ${fmtNum(r.value)} · 오늘 ${fmtPct(r.changePct)}${period !== 'day' ? ` · ${SEC_PER_LABEL[period]} ${Number.isFinite(pctOf(r)) ? fmtPct(pctOf(r)) : '-'}` : ''} · 거래대금 ${fmtInt(Math.round(r.amount / 100))}억원 - 누르면 이 업종 차트`;
  return (
    <div className={`idx-sec ${view === 'heat' ? 'heat' : ''}`}>
      <div className="idx-sec-head">
        <b>업종</b>
        <span className="seg">
          {(['day', 'w1', 'm1'] as SecPer[]).map((p) => (
            <button key={p} className={period === p ? 'on' : ''} onClick={() => props.onPeriod(p)} title={p === 'day' ? '오늘 등락률' : `${SEC_PER_LABEL[p]} 등락률 (${p === 'w1' ? 5 : 20} 거래일 전 종가 대비)`}>
              {SEC_PER_LABEL[p]}
            </button>
          ))}
        </span>
      </div>
      <div className="idx-sec-head">
        <span className="seg">
          <button className={view === 'list' ? 'on' : ''} onClick={() => props.onView('list')}>
            목록
          </button>
          <button className={view === 'heat' ? 'on' : ''} onClick={() => props.onView('heat')} title="타일 크기 = 오늘 거래대금, 색 = 등락률">
            히트맵
          </button>
        </span>
        <button className="mini" onClick={() => props.onSort(sort === 'pct' ? 'code' : 'pct')} title="등락률 순 / 업종 코드 순">
          {sort === 'pct' ? '등락순' : '업종순'}
        </button>
      </div>
      {list.length > 0 && (
        <div className="muted small idx-sec-sum">
          <span className="up">▲{up}</span> <span className="down">▼{down}</span> / {list.length}업종{period !== 'day' ? ` · ${SEC_PER_LABEL[period]}` : ''}
        </div>
      )}
      {!rows && <div className="muted small">{error || '불러오는 중…'}</div>}
      {rows && !rows.length && <div className="muted small">업종 시세 없음</div>}
      {waiting && <div className="muted small">{props.retError || '업종별 일봉 불러오는 중… (처음 한 번 수십 초)'}</div>}
      {view === 'heat' ? (
        <div className="idx-heat">
          {list.map((r) => {
            const v = pctOf(r);
            const k = Number.isFinite(v) ? Math.abs(v) / max : 0;
            const col = v > 0 ? 'var(--up)' : v < 0 ? 'var(--down)' : 'var(--border)';
            return (
              <button
                key={r.code}
                className={`idx-heat-tile ${picked === r.code ? 'on' : ''}`}
                style={{ flexGrow: Math.max(1, Math.round((Math.max(0, r.amount) / totalAmt) * 100)), background: `color-mix(in srgb, ${col} ${Math.round(12 + k * 55)}%, var(--surface-2))` }}
                onClick={() => onPick(r)}
                title={tip(r)}
              >
                <span className="idx-sec-name">{r.name}</span>
                <b>{Number.isFinite(v) ? fmtPct(v) : '-'}</b>
              </button>
            );
          })}
        </div>
      ) : (
        list.map((r) => {
          const v = pctOf(r);
          return (
            <button key={r.code} className={`idx-sec-row ${picked === r.code ? 'on' : ''}`} onClick={() => onPick(r)} title={tip(r)}>
              <span className="idx-sec-name">{r.name}</span>
              <span className="idx-sec-bar">
                <i className={upDown(Math.sign(v || 0))} style={{ width: `${Number.isFinite(v) ? (Math.abs(v) / max) * 100 : 0}%` }} />
              </span>
              <b className={upDown(Math.sign(v || 0))}>{Number.isFinite(v) ? fmtPct(v) : '-'}</b>
            </button>
          );
        })
      )}
    </div>
  );
}

/** [2026-11-30] index alerts (round 4): a rule per card - change % or value at / above or at / below a number; fires once a day while
 *  the index window is open (Windows notification + a short beep). Display only: nothing trades on it */
type IdxAlert = { id: string; sel: string; kind: 'pct' | 'level'; dir: 'ge' | 'le'; value: number; firedOn?: string; firedAt?: number; firedVal?: number };
const alertText = (a: IdxAlert) => `${cardLabel(a.sel)} ${a.kind === 'pct' ? '등락률' : '값'} ${a.dir === 'ge' ? '≥' : '≤'} ${a.kind === 'pct' ? `${a.value}%` : fmtNum(a.value)}`;
function beep() {
  try {
    const ac = new AudioContext();
    const o = ac.createOscillator();
    const g = ac.createGain();
    o.frequency.value = 880;
    g.gain.value = 0.08;
    o.connect(g).connect(ac.destination);
    o.start();
    o.stop(ac.currentTime + 0.25);
    o.onended = () => void ac.close();
  } catch {
    /* no audio */
  }
}
function AlertWatch({ rule, onFire }: { rule: IdxAlert; onFire: (r: IdxAlert, v: number) => void }) {
  const [method, args] = quoteCallOf(rule.sel);
  const q = useCall<unknown>(method, args, 10000);
  useEffect(() => {
    if (!q.data || rule.firedOn === kstToday()) return;
    const v = quoteValOf(rule.sel, q.data);
    if (!v) return;
    const x = rule.kind === 'pct' ? v.pct : v.value;
    if (!Number.isFinite(x)) return;
    if (rule.dir === 'ge' ? x >= rule.value : x <= rule.value) onFire(rule, x);
  }, [q.data]); // eslint-disable-line react-hooks/exhaustive-deps
  return null;
}
function AlertPanel({ alerts, sel, onChange }: { alerts: IdxAlert[]; sel: string; onChange: (a: IdxAlert[]) => void }) {
  const [f, setF] = useState<{ sel: string; kind: 'pct' | 'level'; dir: 'ge' | 'le'; value: string }>({ sel, kind: 'pct', dir: 'ge', value: '' });
  const v = Number(f.value);
  return (
    <div className="idx-alert-pop">
      {alerts.length ? (
        alerts.map((a) => (
          <div key={a.id} className="idx-alert-row">
            <span>{alertText(a)}</span>
            {a.firedOn === kstToday() ? (
              <span className="warn-text small" title="오늘 알림을 보냈습니다 - 내일 다시 켜집니다">
                {new Date((a.firedAt ?? 0) + 9 * 3600_000).toISOString().slice(11, 16)} 알림{a.firedVal !== undefined ? ` (${a.kind === 'pct' ? fmtPct(a.firedVal) : fmtNum(a.firedVal)})` : ''}
                <button className="mini" onClick={() => onChange(alerts.map((x) => (x.id === a.id ? { ...x, firedOn: undefined } : x)))} title="오늘 다시 켜기">
                  ↺
                </button>
              </span>
            ) : (
              <span className="muted small">대기</span>
            )}
            <button className="mini" onClick={() => onChange(alerts.filter((x) => x.id !== a.id))} title="지우기">
              ✕
            </button>
          </div>
        ))
      ) : (
        <div className="muted small">알림 없음 - 아래에서 추가</div>
      )}
      <div className="idx-alert-add">
        <select value={f.sel} onChange={(e) => setF({ ...f, sel: e.target.value })}>
          {CARD_KEYS.map((k) => (
            <option key={k} value={k}>
              {cardLabel(k)}
            </option>
          ))}
        </select>
        <select value={f.kind} onChange={(e) => setF({ ...f, kind: e.target.value as 'pct' | 'level' })}>
          <option value="pct">등락률(%)</option>
          <option value="level">값</option>
        </select>
        <select value={f.dir} onChange={(e) => setF({ ...f, dir: e.target.value as 'ge' | 'le' })}>
          <option value="ge">이상</option>
          <option value="le">이하</option>
        </select>
        <input type="number" step="any" value={f.value} onChange={(e) => setF({ ...f, value: e.target.value })} placeholder={f.kind === 'pct' ? '예: -2' : '예: 5000'} style={{ width: 80 }} />
        <button disabled={f.value === '' || !Number.isFinite(v)} onClick={() => (onChange([...alerts, { id: `${Date.now()}`, sel: f.sel, kind: f.kind, dir: f.dir, value: v }]), setF({ ...f, value: '' }))}>
          추가
        </button>
      </div>
      <div className="muted small">지수 창이 열려 있는 동안 10초마다 확인, 하루 한 번 알림 (조건이 이미 맞으면 바로 알림). 매매와 무관.</div>
    </div>
  );
}

/** [2026-11-30] 2분할 (round 4): a second card's chart under the main one, same bar size, candles + MA + volume */
// [2026-12-12] (Antigravity) params: the index window's 기간 설정 (moving-average periods) reach the split chart too
function SplitChart({ s, kind, n, style, height, params, onClose }: { s: string; kind: ChartKind; n: number; style: (typeof IDX_STYLES)[number]; height: number; params: IndicatorParams; onClose: () => void }) {
  const c = useCall<ChartRes>('chart', [idxReqOf(s, kind, n)], kind === 'min' ? 30000 : 60000);
  return (
    <div className="idx-split">
      <div className="idx-split-head">
        <b>{cardLabel(s)}</b>
        {c.data?.note && <span className="muted small"> · {c.data.note}</span>}
        <button className="mini" onClick={onClose} title="분할 닫기">
          ✕
        </button>
      </div>
      {c.data?.bars.length ? (
        <PriceChart bars={c.data.bars} kind={kind} n={n} indicators={['ma']} style={style} priceDigits={s === PROXY_SEL ? 0 : 2} volume trades={[]} date="" mode="index" axis="right" left={4} right={64} height={height} params={params} interactive tooltip />
      ) : (
        <div className="empty small">{c.error || (c.data ? c.data.note || '데이터 없음' : '불러오는 중…')}</div>
      )}
    </div>
  );
}

const kstToday = () => new Date(Date.now() + 9 * 3600_000).toISOString().slice(0, 10).replace(/-/g, '');
// [2026-12-08] (user 2026-12-08) VI list columns move / resize / hide (opts.vicols / opts.viw / opts.vicolsHide)
type ViCol = 'name' | 'at' | 'until' | 'kind' | 'gap' | 'count';
const VI_ORDER: ViCol[] = ['name', 'at', 'until', 'kind', 'gap', 'count'];
const VI_COLS: Record<ViCol, ColDef> = {
  name: { label: '종목' },
  at: { label: '발동' },
  until: { label: '해제' },
  kind: { label: '구분' },
  gap: { label: '괴리율', num: true },
  count: { label: '횟수', num: true },
};

export function idxIndOf(v: unknown, ichi: unknown): IndicatorKey[] {
  // [2026-11-30] every key some card offers (the futures card's 베이시스 too) - the card's own menu decides what is drawn
  if (Array.isArray(v)) return IDX_ALL_KEYS.filter((k) => v.includes(k));
  return ichi === false ? ['ma'] : ['ma', 'ichimoku'];
}
const IDX_STYLES = ['candle', 'ohlc', 'line'] as const;
/** drawn lines: horizontal price levels and trend lines (time, price) - the chart window's shape */
type IdxDraw = { h: number[]; t: { t1: number; p1: number; t2: number; p2: number }[] };
/** the ETF's minute chart: trading days to load for an n-minute bar (about 100 bars or more) */
const proxyDays = (n: number) => (n >= 30 ? 10 : n >= 10 ? 5 : n >= 3 ? 2 : 1);

export function IndexWindow({ win }: { win: Win }) {
  const setOpts = useStore((s) => s.setOpts);
  const sel = (win.opts.index as string) || '0001';
  const proxy = sel === PROXY_SEL;
  const fut = sel === FUT_SEL;
  const kf = sel === KF_SEL;
  const fx = sel === FX_SEL;
  /** [2026-11-30] a sector of the card's market drawn instead of the index (업종 panel click), kept per card */
  const subRaw = win.opts.idxSub as { p: string; code: string; name: string } | null | undefined;
  const sub = subRaw && subRaw.p === sel && /^\d{4}$/.test(subRaw.code) ? subRaw : null;
  const chartCode = sub ? sub.code : sel;
  const secOn = win.opts.idxSec !== false;
  const secSort: 'pct' | 'code' = win.opts.idxSecSort === 'code' ? 'code' : 'pct';
  const secPer: SecPer = win.opts.idxSecPer === 'w1' || win.opts.idxSecPer === 'm1' ? win.opts.idxSecPer : 'day';
  const secView: 'list' | 'heat' = win.opts.idxSecView === 'heat' ? 'heat' : 'list';
  /** [2026-11-30] 분할: the second card (not the main card itself) */
  const split = typeof win.opts.idxSplit === 'string' && CARD_KEYS.includes(win.opts.idxSplit) && win.opts.idxSplit !== sel ? (win.opts.idxSplit as string) : null;
  /** [2026-11-30] alert rules of this window */
  const alerts = (Array.isArray(win.opts.idxAlerts) ? win.opts.idxAlerts : []) as IdxAlert[];
  const setAlerts = (a: IdxAlert[]) => setOpts(win.id, { idxAlerts: a });
  const fireAlert = (r: IdxAlert, v: number) => {
    const cur = ((useStore.getState().wins.find((w) => w.id === win.id)?.opts.idxAlerts as IdxAlert[] | undefined) ?? []).find((x) => x.id === r.id);
    if (!cur || cur.firedOn === kstToday()) return;
    const latest = (useStore.getState().wins.find((w) => w.id === win.id)?.opts.idxAlerts as IdxAlert[] | undefined) ?? [];
    setOpts(win.id, { idxAlerts: latest.map((x) => (x.id === r.id ? { ...x, firedOn: kstToday(), firedAt: Date.now(), firedVal: v } : x)) });
    const body = `${alertText(r)} - 지금 ${r.kind === 'pct' ? fmtPct(v) : fmtNum(v)}`;
    try {
      new Notification('지수 알림', { body });
    } catch {
      /* notifications off */
    }
    beep();
  };
  const kind: ChartKind = IDX_KINDS.some(([k]) => k === win.opts.idxKind) ? (win.opts.idxKind as ChartKind) : 'min';
  const n = kind === 'min' && MIN_SIZES.includes(Number(win.opts.idxN)) ? Number(win.opts.idxN) : 1;
  /** [2026-11-30] the chart's indicators (overlays + 보조지표 panes, the chart window's choice list); a window that only had the
   *  일목 check box keeps what it showed */
  const ind = idxIndOf(win.opts.idxInd, win.opts.idxIchi);
  const vol = win.opts.idxVol !== false;
  /** [2026-11-30] indicator periods of this window (the chart window's dialog; HTS defaults until saved) */
  const params = useMemo(() => normalizeParams(win.opts.idxParams as Partial<IndicatorParams> | undefined), [win.opts.idxParams]);
  /** [2026-11-30] buy / sell marks in the indicator panes and name tags on the price lines (the chart window's options, on at first) */
  const sig = win.opts.idxSig !== false;
  const tags = win.opts.idxTags !== false;
  /** [2026-11-30] chart style (the chart window's choice: candles / OHLC bars / line) */
  const style = IDX_STYLES.find((s) => s === win.opts.idxStyle) ?? 'candle';
  /** [2026-11-30] drawing tools (the chart window's): lines kept per card (index code / nq / nqf), shown on every bar size */
  const [tool, setTool] = useState<'none' | 'hline' | 'tline'>('none');
  const draws = (win.opts.idxDraw as Record<string, IdxDraw> | undefined) || {};
  const drawKey = sub ? `${sel}/${sub.code}` : sel;
  const draw: IdxDraw = draws[drawKey] || { h: [], t: [] };
  const saveDraw = (d: IdxDraw) => setOpts(win.id, { idxDraw: { ...draws, [drawKey]: d } });
  const [panel, setPanel] = useState<'' | 'ind' | 'params' | 'vi' | 'alert'>('');
  const indRef = useOutsideClose<HTMLSpanElement>(panel !== '', () => setPanel(''));
  /** [2026-11-30] 투자자 누적 pane: the index market's net buying (억원) or the ETF's own (shares); day..year bars only */
  const domestic = sel in INDEX_INV_MARKET;
  const intraday = kind === 'min';
  // [2026-11-30] minute bars: today's running totals the app recorded (domestic cards only)
  const invPane = ind.includes('investor') && !fut && !sub && (!intraday || domestic);
  const invM: InvMonths = INV_MONTHS.includes(win.opts.idxInvM as InvMonths) ? (win.opts.idxInvM as InvMonths) : 3;
  const mInv = useCall<InvestorDay[]>('indexInvestor', [sel], 60000, domestic);
  const pInv = useCall<InvestorDay[]>('investorDaily', [NQ_PROXY.code], 300000, proxy && invPane);
  const inv = domestic ? mInv : pInv;
  const invRows = invPane ? (inv.data ?? undefined) : undefined;
  const invNote = !invPane || intraday ? '' : inv.error && !inv.data ? `조회 오류: ${inv.error}` : !inv.data ? '불러오는 중…' : inv.data.length ? '' : '투자자 데이터 없음';
  const invLast = domestic && mInv.data?.length ? mInv.data[mInv.data.length - 1] : null;
  /** [2026-11-30] 프로그램 pane: domestic cards only; day..year = cumulative, minutes = today's running total */
  const pgmPane = ind.includes('program') && domestic && !sub;
  const sec = useCall<SectorRow[]>('indexSectors', [sel], 30000, domestic && secOn);
  const secRet = useCall<SectorReturn[]>('sectorReturns', [sel], 600000, domestic && secOn && secPer !== 'day');
  /** [2026-11-30] 등락 종목 pane: the counts this app recorded (asked every minute for a domestic card - that also keeps recording) */
  const brPane = ind.some((k) => RECORD_PANES.includes(k)) && domestic && !sub;
  /** [2026-11-30] 증시자금 / 거래대금 panes (day..year bars, domestic cards) */
  const fundsPane = ind.includes('funds') && domestic && !sub && !intraday;
  const amtPane = ind.includes('amount') && domestic && !sub && !intraday;
  const funds = useCall<FundsDay[]>('marketFunds', [], 600000, fundsPane);
  const amts = useCall<AmountDay[]>('indexAmounts', [sel], 60000, amtPane);
  const noteOf = (on: boolean, r: { data: unknown[] | null; error: string }) => (!on ? undefined : r.error && !r.data ? `조회 오류: ${r.error}` : !r.data ? '불러오는 중…' : r.data.length ? undefined : '데이터 없음');
  const paneNotes = { funds: noteOf(fundsPane, funds), amount: noteOf(amtPane, amts) };
  /** [2026-11-30] VI 발동 종목 of the market (domestic cards), every 30 s */
  const vi = useCall<ViList>('viList', [sel], 30000, domestic);
  const viShown = useCols<ViCol>(win, 'vicols', VI_ORDER).shown;
  const viActive = vi.data ? vi.data.rows.filter((x) => x.active).length : 0;
  const brd = useCall<Breadth>('indexBreadth', [sel], 60000, domestic);
  const brdToday = brd.data && brd.data.date === kstToday() ? brd.data.minutes : [];
  const brdNote = !brPane && !(invPane && intraday) ? '' : brd.error && !brd.data ? `조회 오류: ${brd.error}` : !brd.data ? '불러오는 중…' : intraday ? (brdToday.length ? '' : '오늘 기록 없음 - 장중에 앱이 켜져 있으면 1분마다 기록') : brd.data.days.length ? '' : '기록한 날 없음 - 장중에 앱이 켜져 있으면 그날 값을 기록';
  const pgD = useCall<ProgramDay[]>('indexProgram', [sel], 60000, domestic);
  const pgM = useCall<ProgramMinute[]>('indexProgramToday', [sel], 60000, domestic);
  const pgLast = pgD.data?.length ? pgD.data[pgD.data.length - 1] : null;
  const pgSrc = intraday ? pgM : pgD;
  const pgmNote = !pgmPane ? '' : pgSrc.error && !pgSrc.data ? `조회 오류: ${pgSrc.error}` : !pgSrc.data ? '불러오는 중…' : pgSrc.data.length ? '' : '프로그램 데이터 없음';
  const pgFirst = intraday && pgM.data?.length ? pgM.data[0].hm : '';
  const chartInd = useMemo(
    () => ind.filter((k) => (k !== 'investor' || invPane) && (k !== 'program' || pgmPane) && (!RECORD_PANES.includes(k) || brPane) && (k !== 'funds' || fundsPane) && (k !== 'amount' || amtPane) && (k !== 'basis' || (kf && ind.includes('basis')))),
    [ind.join(), invPane, pgmPane, brPane, fundsPane, amtPane, kf], // eslint-disable-line react-hooks/exhaustive-deps
  );
  const hlNow = brd.data?.highLow;
  const hlTxt = (n: number) => (n >= HIGHLOW_CAP ? `${HIGHLOW_CAP}+` : String(n));
  const nq = useCall<NqFutures>('nqFutures', [], 60000);
  const req = idxChartReq(proxy ? { code: NQ_PROXY.code, kind, n, ...(kind === 'min' ? { days: proxyDays(n) } : {}) } : { code: fut ? NQ_FUTURES.code : kf ? K200F.code : fx ? FX_USD.code : chartCode, kind, n, index: true });
  const c = useCall<ChartRes>('chart', [req], kind === 'min' ? 30000 : 60000);
  /** [2026-11-30] hover crosshair and the floating value box (on at first) */
  const cross = win.opts.idxCross !== false;
  const tip = win.opts.idxTip !== false;
  // [2026-11-30] the official previous close (the cards' change basis) for the chart's change % / 전일 종가 line
  const iq = useCall<IndexQuote>('index', [chartCode], 60000, !proxy && !fut && !kf && !fx);
  // [2026-11-30] KOSPI200 futures / USD-KRW quotes (cards every 10 s / 60 s; the chart's previous close)
  const kq = useCall<KFutQuote>('k200Futures', [], 10000);
  const fq = useCall<IndexQuote>('fxQuote', [], 60000);
  /** [2026-11-30] 베이시스 pane: the KOSPI200 bars of the same size under the futures chart */
  const basisPane = kf && ind.includes('basis');
  const spot = useCall<ChartRes>('chart', [idxChartReq({ code: '2001', kind, n, index: true })], kind === 'min' ? 30000 : 60000, basisPane);
  /** [2026-11-30] comparison line (opts.idxCmp), not the card's own chart */
  const cmpSel = CMP_CHOICES.find((x) => x.k === win.opts.idxCmp && x.k !== sel) ?? null;
  const cmp = useCall<ChartRes>('chart', [idxChartReq({ code: cmpSel?.code ?? '', kind, n, index: true })], kind === 'min' ? 30000 : 60000, !!cmpSel && !proxy);
  const cmpObj = useMemo(() => (cmpSel && cmp.data?.bars.length ? { name: cmpSel.label, bars: cmp.data.bars } : undefined), [cmpSel?.k, cmp.data]); // eslint-disable-line react-hooks/exhaustive-deps
  const pq = useCall<Quote>('quote', [NQ_PROXY.code], 60000, proxy);
  const refClose = proxy ? pq.data?.prevClose : fut ? nq.data?.prevClose : kf ? kq.data?.prevClose : fx ? (fq.data ? fq.data.value - fq.data.change : undefined) : iq.data ? iq.data.value - iq.data.change : undefined;
  /** [2026-11-30] wheel zoom kept per card + bar size while the window is open; ⟲ resets it */
  const [zoom, setZoom] = useState<Record<string, number>>({});
  const [chartKey, setChartKey] = useState(0);
  const zoomKey = `${chartCode}/${kind}/${n}`;
  // the 5 / 15 / 30 minute returns always come from 1-minute bars, whatever the chart shows
  const proxy1 = useCall<ChartRes>('chart', [idxChartReq({ code: NQ_PROXY.code, kind: 'min' as const, n: 1, days: 1 })], 60000, proxy && !(kind === 'min' && n === 1));
  const minBars = fut ? nq.data?.bars : proxy ? (kind === 'min' && n === 1 ? c.data?.bars : proxy1.data?.bars) : undefined;
  const now = Date.now();
  const rets = (proxy || fut) && minBars?.length ? ([5, 15, 30] as const).map((m) => [m, fut ? retOverMinutes(minBars, m, now, FUT_MAX_AGE_MS, false) : retOverMinutes(minBars, m, now)] as const) : null;
  const futAt = nq.data?.lastBarAt ?? null;
  const futLag = futAt === null ? null : Math.max(0, Math.round((now - futAt - 60_000) / 60_000));
  const box = useRef<HTMLDivElement>(null);
  const [ch, setCh] = useState(220);
  const mainH = Math.max(120, Math.round((ch - 24) * 0.58));
  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setCh(Math.max(120, el.clientHeight - 4)));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return (
    <div className="index-win">
      <div className="idx-row">
        {INDEXES.map((i) => (
          <IndexCard key={i.code} code={i.code} on={sel === i.code} onPick={() => setOpts(win.id, { index: i.code, idxSub: null })} />
        ))}
        <K200FCard q={kq.data} error={kq.error} on={kf} onPick={() => setOpts(win.id, { index: KF_SEL })} />
        <FuturesCard f={nq.data} error={nq.error} on={fut} onPick={() => setOpts(win.id, { index: FUT_SEL })} />
        <FxCard q={fq.data} error={fq.error} on={fx} onPick={() => setOpts(win.id, { index: FX_SEL })} />
        <ProxyCard on={proxy} onPick={() => setOpts(win.id, { index: PROXY_SEL })} />
      </div>
      <div className="win-tb idx-tb">
        <span className="seg">
          {IDX_KINDS.map(([k, l]) => (
            <button key={k} className={kind === k ? 'on' : ''} onClick={() => setOpts(win.id, { idxKind: k })} title={`모든 지수 카드의 차트를 ${l}봉으로`}>
              {l}
            </button>
          ))}
        </span>
        {kind === 'min' && (
          <select value={n} onChange={(e) => setOpts(win.id, { idxN: Number(e.target.value) })}>
            {MIN_SIZES.map((v) => (
              <option key={v} value={v}>
                {v}분
              </option>
            ))}
          </select>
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
          <button onClick={() => saveDraw({ h: [], t: [] })} title="이 지수의 그린 선 모두 지우기" disabled={!draw.h.length && !draw.t.length}>
            지우기
          </button>
        </span>
        {!proxy && (
          <select value={cmpSel?.k ?? ''} onChange={(e) => setOpts(win.id, { idxCmp: e.target.value || null })} title="다른 지수를 이 차트 위에 점선으로 겹쳐 보기 (화면 첫 봉에서 같은 값으로 시작, 이름표는 그때부터의 등락률)">
            <option value="">비교 없음</option>
            {CMP_CHOICES.filter((x) => x.k !== sel).map((x) => (
              <option key={x.k} value={x.k}>
                비교: {x.label}
              </option>
            ))}
          </select>
        )}
        <select value={style} onChange={(e) => setOpts(win.id, { idxStyle: e.target.value })} title="차트 형태">
          <option value="candle">캔들</option>
          <option value="ohlc">OHLC 바</option>
          <option value="line">라인</option>
        </select>
        <span className="dropdown" ref={indRef}>
          <button className={panel === 'ind' ? 'on' : ''} onClick={() => setPanel(panel === 'ind' ? '' : 'ind')} title="이동평균 · 일목 등 가격 차트 지표와 MACD · RSI 등 보조지표 칸">
            지표 ({ind.length + (vol ? 1 : 0)}) ▾
          </button>
          {panel === 'ind' && (
            <FloatPop className="popover ind-pop" onMouseDown={(e) => e.stopPropagation()}>
              <IndicatorToggles value={ind} onChange={(v) => setOpts(win.id, { idxInd: v })} kind={kind} keys={domestic ? IDX_IND_KEYS : proxy ? IDX_IND_KEYS_ETF : kf ? IDX_IND_KEYS_KF : IDX_IND_KEYS_FUT} params={params} volume={vol} onVolume={(on) => setOpts(win.id, { idxVol: on })} titles={domestic ? { investor: IDX_INV_TITLE } : undefined} intradayOk={domestic ? ['investor'] : undefined} />
              <span className="ind-pop-foot">
                <label className="check" title="보조지표 창에 매수(빨강 ▲) / 매도(파랑 ▼) 신호 표시">
                  <input type="checkbox" checked={sig} onChange={(e) => setOpts(win.id, { idxSig: e.target.checked })} /> 매수/매도 신호
                </label>
                <label className="check" title="이동평균·일목 등 가격 차트의 선마다 이름을 빈 곳에 표시">
                  <input type="checkbox" checked={tags} onChange={(e) => setOpts(win.id, { idxTags: e.target.checked })} /> 선 이름
                </label>
                <label className="check" title="마우스 위치에 가로 · 세로 점선과 가격표">
                  <input type="checkbox" checked={cross} onChange={(e) => setOpts(win.id, { idxCross: e.target.checked })} /> 십자선
                </label>
                <label className="check" title="마우스가 가리키는 봉의 시가 · 고가 · 저가 · 종가 · 거래량 · 등락률과 지표 값을 떠 있는 상자로">
                  <input type="checkbox" checked={tip} onChange={(e) => setOpts(win.id, { idxTip: e.target.checked })} /> 툴팁
                </label>
                <button className="mini" onClick={() => setPanel('params')}>
                  기간 설정…
                </button>
              </span>
            </FloatPop>
          )}
          {/* inside the same outside-click box as the menu, so a click on it is not taken as a click outside the open dialog */}
          <button style={{ marginLeft: 5 }} className={panel === 'params' ? 'on' : ''} onClick={() => setPanel(panel === 'params' ? '' : 'params')} title="지표 기간 (이동평균선 선택, 볼린저, RSI, MACD, 일목 등) - 이 지수 창에만 적용">
            기간 설정
          </button>
          {panel === 'params' && <ParamsDialog value={params} onSave={(p) => setOpts(win.id, { idxParams: p })} onClose={() => setPanel('')} />}
        </span>
        {(invPane || (pgmPane && !intraday)) && (
          <span className="seg" title={`투자자 · 프로그램 누적 순매수 기간${inv.error && invPane ? ` - 조회 오류: ${inv.error}` : ''}`}>
            {INV_MONTHS.map((m) => (
              <button key={m} className={invM === m ? 'on' : ''} onClick={() => setOpts(win.id, { idxInvM: m })}>
                {INV_MONTHS_LABEL[m]}
              </button>
            ))}
          </span>
        )}
        <select value={split ?? ''} onChange={(e) => setOpts(win.id, { idxSplit: e.target.value || null })} title="다른 카드의 차트를 아래에 함께 (같은 봉 단위)">
          <option value="">분할 없음</option>
          {CARD_KEYS.filter((k) => k !== sel).map((k) => (
            <option key={k} value={k}>
              분할: {cardLabel(k)}
            </option>
          ))}
        </select>
        <span className="dropdown">
          <button className={panel === 'alert' ? 'on' : ''} onClick={() => setPanel(panel === 'alert' ? '' : 'alert')} title="지수 알림 - 등락률 / 값이 정한 수를 넘으면 알림 (하루 한 번, 매매와 무관)">
            알림{alerts.length ? ` (${alerts.length})` : ''}
            {alerts.some((a) => a.firedOn === kstToday()) && <b className="warn-text"> ●</b>} ▾
          </button>
          {panel === 'alert' && (
            <FloatPop className="popover" onMouseDown={(e) => e.stopPropagation()}>
              <AlertPanel alerts={alerts} sel={sel} onChange={setAlerts} />
            </FloatPop>
          )}
        </span>
        {domestic && (
          <span className="dropdown">
            <button className={panel === 'vi' ? 'on' : ''} onClick={() => setPanel(panel === 'vi' ? '' : 'vi')} title="오늘 VI(변동성 완화장치) 발동 종목 - 이 지수 시장 (KIS VI 현황)">
              VI {vi.data ? `${vi.data.rows.length}${vi.data.capped ? '+' : ''}` : ''}
              {viActive > 0 && <b className="warn-text"> ({viActive} 발동 중)</b>} ▾
            </button>
            {panel === 'vi' && (
              <FloatPop className="popover vi-pop" onMouseDown={(e) => e.stopPropagation()}>
                {!vi.data ? (
                  <div className="muted small">{vi.error || '불러오는 중…'}</div>
                ) : !vi.data.rows.length ? (
                  <div className="muted small">오늘 VI 발동 종목 없음</div>
                ) : (
                  <table className="small q-cols vi-table">
                    <MovableHead win={win} cols={VI_COLS} all={VI_ORDER} oKey="vicols" wKey="viw" />
                    <tbody>
                      {vi.data.rows.map((x) => (
                        <tr key={`${x.code}-${x.at}`} className="vi-row" onClick={() => void useStore.getState().open('chart', { code: x.code })} title={`${x.name} (${x.code}) 발동가 ${fmtInt(x.price)} - 누르면 차트`}>
                          {viShown.map((k) => {
                            switch (k) {
                              case 'name':
                                return <td key={k}>{x.name}</td>;
                              case 'at':
                                return <td key={k} className="mono">{x.at.slice(0, 2)}:{x.at.slice(2, 4)}</td>;
                              case 'until':
                                return <td key={k} className="mono">{x.active ? <b className="warn-text">발동 중</b> : `${x.until.slice(0, 2)}:${x.until.slice(2, 4)}`}</td>;
                              case 'kind':
                                return <td key={k}>{x.kind === '2' ? '동적' : x.kind === '3' ? '정적+동적' : '정적'}</td>;
                              case 'gap':
                                return <td key={k} className={`num ${upDown(Math.sign(x.gap))}`}>{fmtPct(x.gap)}</td>;
                              default:
                                return <td key={k} className="num">{x.count}</td>;
                            }
                          })}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
                {vi.data?.capped && <div className="muted small">KIS 가 한 번에 {VI_CAP}종목까지만 줍니다 (최근 순).</div>}
              </FloatPop>
            )}
          </span>
        )}
        {domestic && (
          <button className={secOn ? 'on' : ''} onClick={() => setOpts(win.id, { idxSec: !secOn })} title="업종별 등락률 칸 보이기 / 숨기기 (업종을 누르면 그 업종 차트)">
            업종
          </button>
        )}
        {sub && (
          <span className="idx-sub" title={`${sub.name} (${sub.code}) 업종 차트 - ✕ 또는 지수 카드를 누르면 지수로`}>
            {sub.name}
            <button className="mini" onClick={() => setOpts(win.id, { idxSub: null })}>
              ✕
            </button>
          </span>
        )}
        <button className="mini" onClick={() => (setChartKey((k) => k + 1), setZoom((z) => ({ ...z, [zoomKey]: 0 })))} title="확대·이동 초기화 (차트 더블클릭)">
          ⟲
        </button>
        <span className="muted small">
          {c.loading && !c.data ? '불러오는 중…' : c.data ? `${c.data.bars.length.toLocaleString()}봉` : ''}
          {fut && kind === 'min' ? ' · 선물 분봉은 약 10분 지연' : kind === 'min' && !proxy && !fx ? ` · ${kf ? '선물' : '지수'} 분봉은 최근 약 100봉` : ''}
          {c.data?.note ? ` · ${c.data.note}` : ''}
          {cmpSel && cmp.data && !cmp.data.bars.length ? ` · 비교 ${cmpSel.label}: ${cmp.data.note || '데이터 없음'}` : cmpSel && cmp.error ? ` · 비교 조회 오류: ${cmp.error}` : ''}
          {(brPane || (invPane && intraday && domestic)) && brd.data ? (intraday ? (brdToday.length ? ` · 시장 기록은 ${brdToday[0].hm.slice(0, 2)}:${brdToday[0].hm.slice(2)}부터` : '') : ` · 시장 기록 ${brd.data.days.length}일`) : ''}
          {pgmPane && intraday && pgFirst ? ` · 프로그램 분 단위는 ${pgFirst.slice(0, 2)}:${pgFirst.slice(2)}부터 (앱이 조회한 동안 모은 값)` : ''}
        </span>
      </div>
      {domestic && (
        <div className="idx-note idx-inv" title="이 지수 시장 전체의 투자자별 순매수 금액 (KIS 시장별 투자자매매동향, 장중에는 그때까지의 누계)">
          <p>
            {invLast ? (
              <>
                <span className="muted">
                  {invLast.date === kstToday() ? '오늘' : `${+invLast.date.slice(4, 6)}/${+invLast.date.slice(6, 8)}`} {INDEX_INV_MARKET[sel] === 'KSQ' ? '코스닥' : '코스피'} 순매수 (억원)
                </span>
                {(
                  [
                    ['개인', invLast.person],
                    ['외국인', invLast.foreign],
                    ['기관', invLast.institution],
                  ] as const
                ).map(([l, v]) => (
                  <span key={l}>
                    {l} <b className={upDown(Math.sign(v))}>{fmtEok(v)}</b>
                  </span>
                ))}
                {hlNow && (
                  <span title={`신고가: ${hlNow.highs.map((x) => x.name).join(', ') || '없음'}\n신저가: ${hlNow.lows.map((x) => x.name).join(', ') || '없음'}\n(KIS 신고·신저 근접 순위, 한 번에 ${HIGHLOW_CAP}개까지)`}>
                    신고가 <b className="up">{hlTxt(hlNow.highs.length)}</b> · 신저가 <b className="down">{hlTxt(hlNow.lows.length)}</b>
                  </span>
                )}
                {pgLast && pgLast.date === invLast.date && (
                  <span title="프로그램 순매수 (억원) - 전체 = 비차익 + 차익">
                    프로그램 <b className={upDown(Math.sign(pgLast.whole))}>{fmtEok(pgLast.whole)}</b>
                    <span className="muted small">
                      {' '}
                      (비차익 {fmtEok(pgLast.nabt)} · 차익 {fmtEok(pgLast.arbt)})
                    </span>
                  </span>
                )}
              </>
            ) : (
              <span className="muted">{mInv.error ? `투자자 동향 조회 오류: ${mInv.error}` : '투자자 동향 불러오는 중…'}</span>
            )}
          </p>
        </div>
      )}
      {kf && (
        <div className="idx-note">
          <p>
            {kq.data ? (
              <>
                <span>
                  시장 베이시스 <b className={upDown(Math.sign(kq.data.basis))}>{kq.data.basis.toFixed(2)}</b>
                </span>
                <span className="muted">이론 베이시스 {kq.data.theoBasis.toFixed(2)} · 괴리율 {kq.data.gap.toFixed(2)}%</span>
                <span>
                  미결제약정 {fmtInt(kq.data.openInt)} <span className={upDown(Math.sign(kq.data.openIntChg))}>({kq.data.openIntChg > 0 ? '+' : ''}{fmtInt(kq.data.openIntChg)})</span>
                </span>
                <span className="muted">
                  {kq.data.code} · 만기 {+kq.data.lastTradeDate.slice(4, 6)}/{+kq.data.lastTradeDate.slice(6, 8)} ({kq.data.daysLeft}일)
                </span>
              </>
            ) : (
              <span className="muted">{kq.error || '선물 시세 불러오는 중…'}</span>
            )}
          </p>
        </div>
      )}
      {fx && kind === 'min' && (
        <div className="idx-note">
          <p className="muted small">원/달러는 KIS 에서 분봉을 주지 않습니다. 일·주·월·년봉을 고르세요.</p>
        </div>
      )}
      {fut && (
        <div className="idx-note">
          <p>
            {rets ? (
              rets.map(([m, v]) => (
                <span key={m}>
                  {m}분 <b className={v === null ? 'muted' : upDown(Math.sign(v))}>{v === null ? '-' : fmtPct(v)}</b>
                </span>
              ))
            ) : (
              <span className="muted">{nq.error || '분봉 불러오는 중…'}</span>
            )}
            {futAt !== null && (
              <span className={futLag !== null && futLag > 30 ? 'warn-text' : 'muted'}>
                최근 봉 {new Date(futAt + 9 * 3600_000).toISOString().slice(11, 16)} · {futLag}분 전
              </span>
            )}
          </p>
          <p className="muted small">
            {NQ_FUTURES.full} (KIS 해외지수 시세). 실시간이 아니라 약 10분 늦게 들어오므로 등락률도 그만큼 지난 값입니다. 지금 움직임은 옆의 나스닥100 (ETF) 카드를 보세요(정규장만).
            참고용이며 봇의 매매 판단과 반등 알림에는 쓰지 않습니다.
          </p>
        </div>
      )}
      {proxy && (
        <div className="idx-note">
          <p>
            {rets ? (
              rets.map(([m, v]) => (
                <span key={m}>
                  {m}분 <b className={v === null ? 'muted' : upDown(Math.sign(v))}>{v === null ? '-' : fmtPct(v)}</b>
                </span>
              ))
            ) : (
              <span className="muted">분봉 불러오는 중…</span>
            )}
          </p>
          <p className="muted small">
            {NQ_PROXY.full}({NQ_PROXY.code}) ETF 시세입니다. 실제 선물 시세(나스닥100 선물 카드)는 약 10분 늦게 들어오므로, 정규장에 선물과 함께 움직이는 이 ETF 를 실시간 대용으로
            보여 줍니다(환율 영향 포함). 09:00 전과 15:30 뒤에는 갱신되지 않습니다. 참고용이며 봇의 매매 판단과 반등 알림에는 쓰지 않습니다.
          </p>
        </div>
      )}
      {alerts.map((a) => (
        <AlertWatch key={a.id} rule={a} onFire={fireAlert} />
      ))}
      <div className="idx-body">
      <div className="idx-chart" ref={box} onMouseDown={() => panel && setPanel('')}>
        {c.data?.bars.length ? (
          <PriceChart
            key={`${chartKey}/${zoomKey}`}
            bars={c.data.bars}
            priceDigits={proxy ? 0 : 2}
            refClose={refClose}
            priceLimits={proxy ? 'etf' : kf ? 'futures' : !sub && (sel === '0001' || sel === '1001') ? 'index' : undefined}
            crosshair={cross}
            viewCount={zoom[zoomKey] || undefined}
            onViewCount={(v) => setZoom((z) => ({ ...z, [zoomKey]: v }))}
            kind={kind}
            n={n}
            indicators={chartInd}
            investor={invRows}
            invMonths={invM}
            invNote={invNote}
            invUnit={domestic ? '억원' : '주'}
            programDays={pgmPane ? (pgD.data ?? undefined) : undefined}
            programMinutes={pgmPane ? (pgM.data ?? undefined) : undefined}
            pgmNote={pgmNote}
            basisSpot={basisPane ? spot.data?.bars : undefined}
            funds={fundsPane ? (funds.data ?? undefined) : undefined}
            amounts={amtPane ? (amts.data ?? undefined) : undefined}
            paneNotes={paneNotes}
            compare={cmpObj}
            mkt={(brPane || (invPane && intraday)) && brd.data ? { minutes: brdToday, days: brd.data.days } : undefined}
            mktNote={brdNote}
            params={params}
            style={style}
            tool={tool}
            hlines={draw.h}
            tlines={draw.t}
            onAddHline={(p) => saveDraw({ ...draw, h: [...draw.h, p] })}
            onAddTline={(l) => saveDraw({ ...draw, t: [...draw.t, l] })}
            signals={sig}
            lineLabels={tags}
            volume={vol}
            paneHeights={win.opts.idxPaneH as Record<string, number> | undefined}
            onPaneHeights={(m) => setOpts(win.id, { idxPaneH: m })}
            onRemovePane={(k) => (k === 'volume' ? setOpts(win.id, { idxVol: false }) : setOpts(win.id, { idxInd: ind.filter((x) => x !== k) }))}
            trades={[]} date="" mode="index" axis="right" left={4} right={64} height={split ? mainH : ch} interactive tooltip={tip} />
        ) : (
          <div className="empty small">{c.error || '지수 차트 불러오는 중…'}</div>
        )}
        {split && <SplitChart s={split} kind={kind} n={n} style={style} height={Math.max(100, ch - mainH - 24)} params={params} onClose={() => setOpts(win.id, { idxSplit: null })} />}
      </div>
      {domestic && secOn && (
        <SectorPanel
          rows={sec.data}
          error={sec.error}
          sort={secSort}
          onSort={(s) => setOpts(win.id, { idxSecSort: s })}
          returns={secRet.data}
          retError={secRet.error}
          period={secPer}
          onPeriod={(p) => setOpts(win.id, { idxSecPer: p })}
          view={secView}
          onView={(v) => setOpts(win.id, { idxSecView: v })}
          picked={sub?.code ?? ''}
          onPick={(r) => setOpts(win.id, { idxSub: sub?.code === r.code ? null : { p: sel, code: r.code, name: r.name } })}
        />
      )}
      </div>
    </div>
  );
}

// [2026-12-08] (user 2026-12-08) news columns (with a header row now) move / resize / hide (opts.ncols / opts.nw / opts.ncolsHide)
type NCol = 'time' | 'title' | 'source';
const NEWS_ORDER: NCol[] = ['time', 'title', 'source'];
const NEWS_COLS: Record<NCol, ColDef> = { time: { label: '시각' }, title: { label: '제목' }, source: { label: '출처' } };

export function NewsWindow({ win }: { win: Win }) {
  const r = useCall<NewsRow[]>('news', [win.code], 60000);
  const sym = useSymbol(win.code);
  const nShown = useCols<NCol>(win, 'ncols', NEWS_ORDER).shown;
  return (
    <div className="list-win">
      <div className="win-tb">
        <SymbolSearch compact value={win.code} onPick={(c) => useStore.getState().setCode(win.id, c)} />
        <b>{sym?.name || win.code}</b> <span className="mono muted">{win.code}</span>
      </div>
      {r.error && <p className="err">{r.error}</p>}
      <div className="tab-scroll">
        <table className="grid q-cols">
          <MovableHead win={win} cols={NEWS_COLS} all={NEWS_ORDER} oKey="ncols" wKey="nw" fit="time" />
          <tbody>
            {(r.data || []).map((n, i) => (
              <tr key={i}>
                {nShown.map((k) =>
                  k === 'time' ? (
                    <td key={k} className="mono muted small nowrap">
                      {n.date.slice(4, 6)}.{n.date.slice(6, 8)} {n.time.slice(0, 2)}:{n.time.slice(2, 4)}
                    </td>
                  ) : k === 'title' ? (
                    <td key={k} className="wrap">{n.title}</td>
                  ) : (
                    <td key={k} className="muted small nowrap">{n.source}</td>
                  ),
                )}
              </tr>
            ))}
            {!r.loading && !r.data?.length && !r.error && (
              <tr>
                <td colSpan={nShown.length} className="muted center">뉴스가 없습니다.</td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
