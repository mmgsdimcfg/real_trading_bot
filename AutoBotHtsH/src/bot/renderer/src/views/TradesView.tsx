/*
 * Update log
 * - [2026-12-29] type=feat owner=claude - (user 2026-12-29) 통합 내역 (일간, AutoBotHtsH only): bot + direct orders of the account by order
 *   time, in place of the results list (UnifiedTrades)
 * - [2026-12-18] type=feat - (user 2026-12-18) 사유: the reason code with a Korean description line under it (shared/reasonDoc); a double
 *   click on it opens 설정 at the setting that decides it (focusSetting; the tooltip names the setting)
 * - [2026-12-13] type=fix - (Codex 14th re-review) the bot running / stopped / not known from botRunningOf (shared/strategy): a status
 *   without its running field beside reported running values is the running bot's, as the cards / the summary (was !!status.running)
 * - [2026-12-08] type=fix - VWAP bands: the sell is matched to a signal row up to 15 min before the buy fill (was 5 - a resting
 *   limit buy fills up to 10 min after its signal)
 * - [2026-12-08] type=feat - (user 2026-12-08: VWAP 매매 탭에도 매수 확률 구간별) above the fills: the VWAP real sells by the Edge AI
 *   probability r003 computed on their buy signal bar (strategy_eval_vwap edge_prob) - PaperView ProbBandTable / useVwapEdgeProbs
 * - [2026-11-04] type=feat - Trade results from YYYYMMDD_buy_sell.log: headline numbers, cumulative realized P&L over the day,
 *   P&L by sell condition, and the trade table (Korean convention: gain red, loss blue)
 * - [2026-11-30] type=feat - (user 2026-11-30) the 가상 rows / cells follow "제세금 포함" per method like the real ones: on = net
 *   (as before), off = before costs (rangeResults paperOf / paperDaySum)
 * - [2026-11-11] type=feat - "제세금 포함" switch (store.feesIncluded, shared with 보유 현황): every P&L figure (KPIs, cumulative
 *   line, per-condition bars, table) is shown net of the estimated commission + sell tax (shared/fees) - the log's 수익금액 is gross
 * - [2026-11-27] type=feat - 매매 방식 · 모드별 결과 (user 2026-11-27): a table on top with one row per method and mode - 규칙 매매
 *   (실제), Edge AI 매매 (실제 / 가상), VWAP 매매 (실제 / 가상) - what each does now, its buys / sells / win rate / P&L of the
 *   day. A real row filters this tab to that method (KPIs, charts, table), a paper row opens the 가상 매매 tab on that book. Each
 *   trade row carries its method (shared/strategy: from the buy block / sell reason r003 logs)
 * - [2026-11-27] type=feat - 기간 (user 2026-11-27): 일간 / 주간 / 월간 / 직접 지정. A range shows the same method x mode table summed
 *   over its days (main 'results:range': each day's buy_sell log and both paper books) and a per-day table under it; a day row
 *   opens that day. The day-level KPIs / charts / list are shown for 일간 only
 * - [2026-11-27] type=feat - Column widths adjustable by dragging a header edge (useColWidths; double click / 열 너비 초기화 = default)
 * - [2026-11-30] type=fix - per-condition bars: a loss's amount drawn outside the bar's left end, room on both sides (condDomain)
 * - [2026-11-30] type=feat - (user 2026-11-30) 누적 실현 손익 by method: one line per method that sold + the total (cumByMethod), a
 *   legend with each method's total (click = hide / show the line), the tooltip lists every method at that point
 * - [2026-11-30] type=feat - (user 2026-11-30) 매도 조건별 손익 by method: rows grouped by method, each group led by its total row
 *   (method colour) when more than one method sold; labels cut to the axis width (no overrun), the box grows with the rows
 * - [2026-11-30] type=feat - (user 2026-11-30) KPI cards per method: 매도 건수 / 실현 손익 / 승률 / 매수 건수 each list the methods
 *   with fills shown (kpiByMethod)
 * - [2026-11-30] type=feat - (user 2026-11-30) 기간별 결과 표: every cell (method x mode, 실제 합계, the 합계 row) shows the win rate
 *   of its sells under the P&L (unknown results left out; hover = wins / losses)
 */

import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { NxtTag } from '../components/NxtTag';
import { Bar, BarChart, CartesianGrid, Cell, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis, LabelList } from 'recharts';
import { useStore } from '../store';
import { staysHere, syncCode } from '../showCode';
import { ColGrip, ColGroup, ColReset, colTable, useColWidths, ColTr } from '../components/useColWidths';
import { condTitle, fmtInt, fmtKrw, fmtPct, pnlClass } from '../lib';
import { fmtKstTime, ymdDash } from '../../../shared/time';
import { feeLabel, pnlKrw as netKrw, pnlPct as netPct } from '../../../shared/fees';
import { cumByMethod, kpiByMethod, type CumPoint, type MethodKpi } from '../../../shared/cumPnl';
import { textWidth } from '../../../shared/labelLanes';
import { botRunningOf, fillAmount, sideExitKo, strategyOfTrade, strategySummary, TRADE_STRATEGIES, TRADE_STRATEGY_KO, TRADE_STRATEGY_SHORT, type TradeStrategy } from '../../../shared/strategy';
import { edgeProbAt, PAPER_EXIT_KO, paperAsOf, paperTradesFor, probBuckets, type PaperBook, type PaperTrade } from '../../../shared/paper';
import type { Trade } from '../../../shared/types';
import { RULE_VARIANTS, rulePaperFees, type RulePaperBooks, type RuleVariant } from '../../../shared/ruleReplay';
import { peek, put } from '../dataCache';
import { paperKrw, ProbBandTable, usePaperBudget, useVwapEdgeProbs } from './PaperView';
import { liveBlocks, liveNotes, runNotes, runStartMs, unitInfos } from '../../../shared/methodUnits';
import { blockReasonKo, blockShortKo } from '../../../shared/strategyEvents';
import { completedTradeRows, hasFilledQuantity, isYmd, paperFillQuantity, PERIODS, PERIOD_KO, periodRange, rangeCsv, shiftPeriod, sumResults, type DayResults, type Period, type RangeResults, paperDaySum, paperOf } from '../../../shared/rangeResults';
import { unifiedReady, UnifiedTrades } from './UnifiedTrades';
import { tradesRowsCsv } from '../../../shared/csvExport';
import { reasonDoc, targetLabel } from '../../../shared/reasonDoc';

/** how often a range that contains the live day is read again */
const RANGE_REFRESH_MS = 15000;

type PaperRes = { day: string; ok: boolean; trades: PaperTrade[]; error?: string };
/** the day's paper trades of one book (same cache entry as the 가상 매매 tab) */
function usePaperTrades(book: PaperBook | 'edge_all', day: string | undefined, tick: number | undefined, conn: string): PaperTrade[] | null {
  const key = `paper:${book}:${day}`;
  const [res, setRes] = useState<PaperRes | null>(() => (day ? peek<PaperRes>(key) || null : null));
  useEffect(() => {
    if (!day) return;
    let alive = true;
    const kept = peek<PaperRes>(key);
    setRes(kept || null);
    void window.api.getPaper(day, book).then((r) => {
      if (!alive) return;
      if (r.ok) put(key, { day, ...r });
      if (r.ok || !kept) setRes({ day, ...r });
    }).catch(() => {
      if (alive && !kept) setRes(null);
    });
    return () => {
      alive = false;
    };
  }, [day, tick, conn, book]); // eslint-disable-line react-hooks/exhaustive-deps
  return res && res.day === day && res.ok ? res.trades : null;
}

/** [2026-11-30] line colours of the cumulative chart (Edge AI / VWAP as their tags) */
const CUM_COLOR: Record<TradeStrategy, string> = { rule: '#8a8a8a', edge: '#8a63d2', vwap: '#1f9d8f' };

const MODES = ['live', 'paper'] as const;
const MODE_KO = { live: '실전', paper: '가상', all: '전체 모드' };
type Mode = (typeof MODES)[number];
type RuleScope = RuleVariant | 'unknown';
const RULE_LABEL: Record<RuleScope, string> = { normal: '규칙 매매 (Normal)', extended: '규칙 매매 (Extended)', unknown: '규칙 매매 (미분류)' };
const matchesRuleScope = (t: Trade, scope: RuleScope | null) => !scope || ((t.strategy === 'rule' || !t.strategy) && (t.ruleVariant ?? 'unknown') === scope);
type Summary = { turnover: number; unknownAmount: number; buys: number; sells: number; wins: number; pnlKrw: number; unknown?: number };

/** [2026-12-14] (user 2026-12-14: "신규 매수 중단" after the 14:30 buy window looked like a fault) the bot's reason in the label:
 *  the closed buy window is the day's schedule (grey, with the after-session start), a paper unit stopped because the real orders
 *  of its method run says so */
function comparisonState(unit: ReturnType<typeof unitInfos>[number] | undefined, block?: { why: string; after?: string }): { label: string; tone: string; title?: string } {
  if (!unit || unit.state === 'unknown') return { label: '상태 미확인', tone: 'idle' };
  if (unit.mode === 'paper' && unit.state === 'closing') return { label: '실전 우선 · 가상 매수 안 함', tone: 'idle' };
  if (unit.state === 'closing' || unit.stateKo.startsWith('신규 매수 중단')) {
    if (!block) return { label: '신규 매수 중단', tone: 'blocked' };
    const s = blockShortKo(block.why, block.after);
    // (Codex 70) the unit's own state stays in the tooltip ("재시작 후 꺼짐" ...)
    return { label: s.label, tone: s.scheduled ? 'idle' : 'blocked', title: `${unit.stateKo} - ${blockReasonKo(block.why)} (봇 기록: ${block.why})` };
  }
  if (unit.entryRunning) return { label: '실행 중', tone: 'running' };
  return { label: '중지', tone: 'idle' };
}

function comparisonTotals(rows: (Summary | null)[]): Summary | null {
  const total = { buys: 0, sells: 0, wins: 0, pnlKrw: 0, unknown: 0, turnover: 0, unknownAmount: 0 };
  for (const row of rows) {
    if (!row) return null;
    total.buys += row.buys;
    total.sells += row.sells;
    total.wins += row.wins;
    total.pnlKrw += row.pnlKrw;
    total.unknown += row.unknown ?? 0;
    total.turnover += row.turnover;
    total.unknownAmount += row.unknownAmount;
  }
  return total;
}

function comparisonPnl(row: Summary | null) {
  return row && row.sells > (row.unknown ?? 0) ? fmtKrw(row.pnlKrw) : '—';
}

function pricedFill(t: Trade, net: boolean): Trade {
  if (t.side !== 'SELL' || !t.buyPrice || !t.price || !t.qty || (!net && Number.isFinite(t.pnlKrw))) return t;
  return { ...t, pnlKrw: netKrw(t.buyPrice, t.price, t.qty, net), pnlPct: netPct(t.buyPrice, t.price, t.qty, net) };
}

function selectFills(real: Trade[], paper: Trade[], mode: Mode | 'all', strategy: TradeStrategy | 'all'): Trade[] {
  const rows = mode === 'live' ? real : mode === 'paper' ? paper : [...real, ...paper];
  return strategy === 'all' ? rows : rows.filter((t) => strategyOfTrade(t) === strategy);
}

function paperOrderRows(rows: PaperTrade[], strategy: PaperBook, budget: number, net: boolean): Trade[] {
  return paperTradesFor(rows, net).flatMap((t) => {
    const qty = paperFillQuantity(t.entry, budget);
    if (!qty) return [];
    const common = { code: t.code, name: t.name, strategy, qty, paper: true, raw: '' };
    const fills: Trade[] = [];
    if (!t.carriedFrom) fills.push({ ...common, side: 'BUY', ts: t.entryTs, price: t.entry, reason: t.trigger ?? '' });
    if (t.exitTs !== undefined) {
      fills.push({
        ...common, side: 'SELL', ts: t.exitTs, price: t.exit ?? NaN,
        buyPrice: t.entry, buyTs: t.entryTs,
        reason: t.reason ? PAPER_EXIT_KO[t.reason] ?? t.reason : '',
        pnlPct: t.netPct, pnlKrw: paperKrw(t.entry, budget, { netPct: t.netPct }),
      });
    }
    return fills;
  });
}

export function TradesView() {
  const rangeCols = useColWidths('autoboth.cols.rangeCols', 7);
  const tradeCols = useColWidths('autoboth.cols.tradeFillsCols', 11);
  const snap = useStore((s) => s.snapshot);
  const conditions = useStore((s) => s.conditions);
  const select = useStore((s) => s.select);
  const setTab = useStore((s) => s.setTab);
  const focusSetting = useStore((s) => s.focusSetting);
  const sellConds = useStore((s) => s.conditions);
  const net = useStore((s) => s.feesIncluded);
  const setNet = useStore((s) => s.setFeesIncluded);
  const status = useStore((s) => s.status);
  const day = status.date || snap?.date || '';
  const daySnap = snap?.date === day ? snap : null;
  const liveDataKnown = !!(daySnap?.files.length || daySnap?.trades.length);
  const allTrades = useMemo(() => (daySnap?.trades || []).filter((t) => hasFilledQuantity(t) && !t.paper), [daySnap]);
  const control = useStore((s) => s.control);
  const filter = useStore((s) => s.tradeFilter);
  const setFilter = useStore((s) => s.setTradeFilter);
  const openResults = useStore((s) => s.openResults);
  const tick = status.live ? daySnap?.generatedAt : daySnap ? 1 : 0;
  // [2026-11-28, Codex review] in a replay the paper books are cut at the cursor like the real trades (a buy / an exit after it
  // has not happened yet)
  const replayAt = daySnap?.replay?.cursor ?? null;
  const paperEdgeAll = usePaperTrades('edge_all', day, tick, status.conn);
  const paperVwapAll = usePaperTrades('vwap', day, tick, status.conn);
  const paperEdge = useMemo(() => (paperEdgeAll ? paperAsOf(paperEdgeAll, replayAt) : paperEdgeAll), [paperEdgeAll, replayAt]);
  const paperVwap = useMemo(() => (paperVwapAll ? paperAsOf(paperVwapAll, replayAt) : paperVwapAll), [paperVwapAll, replayAt]);
  const budget = usePaperBudget();
  // what each run unit does now, from the running bot only (the same source as the method board)
  const currentNotes = useStore((s) => s.currentTradeNotes);
  // [2026-12-14] (Codex 70) the state and why it is stopped from the same lines and the same reference time
  const { liveNote, liveBlock } = useMemo(() => {
    const pick = (notes: Parameters<typeof liveNotes>[0], ref: number, since: number) =>
      ({ liveNote: liveNotes(notes, ref, since), liveBlock: liveBlocks(notes, ref, since) });
    if (status.live) return pick(daySnap?.strategyNotes, daySnap?.lastLineTs || 0, runStartMs(control.status));   // [2026-12-13] this run's lines
    if (currentNotes?.date !== status.serverDate || !currentNotes) return { liveNote: {}, liveBlock: {} };
    // (Codex / Antigravity 6th re-review) the same KST start as the live branch (Date.parse read the KST text as local time)
    return pick(runNotes(currentNotes.strategyNotes, runStartMs(control.status)), Date.now(), 0);
  }, [currentNotes, status.live, status.serverDate, daySnap, control.status]);
  const units = useMemo(
    () => unitInfos(control, status.conn === 'connected' ? botRunningOf(control) : null, { dryRun: !!control.status?.dry_run, liveNote }),
    [control, liveNote, status.conn],
  );
  const [orderMode, setOrderMode] = useState<Mode | 'all'>('live');
  const [fillScope, setFillScope] = useState<'completed' | 'all'>('completed');
  const [unifiedOn, setUnifiedOn] = useState(false);
  const [ruleScope, setRuleScope] = useState<RuleScope | null>(null);
  const [ruleReplay, setRuleReplay] = useState<{ day: string; books: RulePaperBooks } | null>(null);
  const [ruleRev, setRuleRev] = useState(0);
  const [ruleRunning, setRuleRunning] = useState(false);
  const [ruleError, setRuleError] = useState('');
  useEffect(() => {
    if (!day) return;
    let alive = true;
    window.api.getRulePaper(day).then((books) => {
      if (alive) setRuleReplay({ day, books });
    }).catch(() => {
      if (alive) setRuleReplay(null);
    });
    return () => { alive = false; };
  }, [day, tick, status.conn, ruleRev]);
  const rulePaperLiveRunning = units.some((u) => (u.key === 'rule_normal_paper' || u.key === 'rule_ext_paper') && u.entryRunning === true);
  const dayRuleBooks = ruleReplay?.day === day ? ruleReplay?.books : null;
  const dayRuleFills = useMemo(() => [...(dayRuleBooks?.normal ?? []), ...(dayRuleBooks?.extended ?? [])]
    .filter((t) => replayAt === null || t.ts <= replayAt).map((t) => rulePaperFees(t, net)), [dayRuleBooks, replayAt, net]);
  // every method's real trades (net when the switch is on) for the summary table, whatever the filter
  const allRows = useMemo(() => allTrades.map((t) => pricedFill(t, net)), [allTrades, net]);
  const byStrategy = useMemo(() => strategySummary(allRows), [allRows]);
  const paperRow = (rows: PaperTrade[] | null) => (rows ? paperOf(paperDaySum(rows, budget.krw), net) : null);
  const paperSum: Record<PaperBook, ReturnType<typeof paperRow>> = { edge: paperRow(paperEdge), vwap: paperRow(paperVwap) };
  const paperOrders = useMemo(() => [
    ...paperOrderRows(paperEdge ?? [], 'edge', budget.krw, net),
    ...paperOrderRows(paperVwap ?? [], 'vwap', budget.krw, net),
    ...dayRuleFills,
  ], [paperEdge, paperVwap, budget.krw, net, dayRuleFills]);
  const trades = useMemo(() => selectFills(allRows, paperOrders, orderMode, filter).filter((t) => filter !== 'rule' || matchesRuleScope(t, ruleScope)), [allRows, paperOrders, orderMode, filter, ruleScope]);
  const sells = useMemo(() => trades.filter((t) => t.side === 'SELL'), [trades]);
  // [2026-12-08] (user 2026-12-08: VWAP 매매 탭에도 매수 확률 구간별) the VWAP real sells by the Edge AI probability r003 computed
  // on their buy signal bar (strategy_eval_vwap edge_prob, mode live; the row at or before the buy fill within 15 min - the
  // resting limit buy waits up to VWAP_ENTRY_LIMIT_WAIT_MIN (10) before it fills)
  const vwapSells = useMemo(() => sells.filter((t) => strategyOfTrade(t) === 'vwap' && !t.paper && !t.hand && t.buyTs !== undefined), [sells]);
  const vwapEdge = useVwapEdgeProbs(day, useMemo(() => [...new Set(vwapSells.map((t) => t.code))], [vwapSells]), tick, 'live');
  const vwapBands = useMemo(
    () =>
      vwapEdge.day === day
        ? probBuckets(
            vwapSells.map((t) => ({ t, prob: edgeProbAt(vwapEdge.rows[t.code] || [], t.buyTs!, 15 * 60_000) })),
            0.02,
            (x) => (Number.isFinite(x.t.pnlPct as number) ? (x.t.pnlPct as number) : undefined),
          )
        : [],
    [vwapSells, vwapEdge, day],
  );
  const total = sells.reduce((a, t) => a + (t.pnlKrw || 0), 0);
  const wins = sells.filter((t) => (t.pnlKrw || 0) > 0).length;
  /** sells whose result is known (a hand sale without price / cost is not a loss) */
  const knownSells = sells.filter((t) => Number.isFinite(t.pnlKrw as number)).length;
  const kpis = useMemo(() => kpiByMethod(trades, sells), [trades, sells]);

  // [2026-11-30] (user 2026-11-30) one line per trading method + the total (the line starts at 0 at the first buy of the day)
  const cumRes = useMemo(() => cumByMethod(sells, trades.reduce((m, t) => Math.min(m, Number.isFinite(t.ts) ? t.ts : m), Infinity)), [sells, trades]);
  const cum = cumRes.points;
  /** lines hidden by a click on the legend */
  const [cumOff, setCumOff] = useState<string[]>([]);
  const cumLines = [
    ...(cumRes.methods.length > 1 ? [{ key: 'total', label: '전체', color: 'var(--text)', w: 2.5 }] : []),
    ...cumRes.methods.map((m) => ({ key: m, label: TRADE_STRATEGY_KO[m], color: CUM_COLOR[m], w: cumRes.methods.length > 1 ? 1.6 : 2 })),
  ];
  const lastCum = cum[cum.length - 1];

  // [2026-11-30] (user 2026-11-30 "매도 조건별 손익 차트도 방식별로") rows grouped by method (규칙 / Edge AI / VWAP order), each
  // group led by its total row when more than one method sold; the conditions of a group by P&L
  const byCond = useMemo(() => {
    type Row = { key: string; sum: number; n: number; label: string; m: TradeStrategy; total?: boolean };
    const m = new Map<string, Row>();
    for (const t of sells) {
      const st = strategyOfTrade(t);
      const side = st !== 'rule' ? sideExitKo(t.reason) : '';
      const k = side ? `${st}:${side}` : `${st}:${t.condKey || 'UNKNOWN'}`;
      const e = m.get(k) || { key: k, sum: 0, n: 0, label: side ? `${TRADE_STRATEGY_SHORT[st]} ${side}` : condTitle(conditions, 'sell', t.condKey || 'UNKNOWN'), m: st };
      e.sum += t.pnlKrw || 0;
      e.n++;
      m.set(k, e);
    }
    const rows = [...m.values()];
    const methods = TRADE_STRATEGIES.filter((s) => rows.some((r) => r.m === s));
    const out: Row[] = [];
    for (const s of methods) {
      const g = rows.filter((r) => r.m === s).sort((a, b) => a.sum - b.sum);
      if (methods.length > 1) {
        out.push({ key: `total:${s}`, sum: g.reduce((a, r) => a + r.sum, 0), n: g.reduce((a, r) => a + r.n, 0), label: `${TRADE_STRATEGY_KO[s]} 합계`, m: s, total: true });
        // a rule condition's title gets the method so each row says whose it is
        out.push(...g.map((r) => (s === 'rule' ? { ...r, label: `${TRADE_STRATEGY_SHORT.rule} ${r.label}` } : r)));
      } else out.push(...g);
    }
    return out;
  }, [sells, conditions]);

  // ---- [2026-11-27] period: the viewed day, or a range of days read by the main process -------------------------------------
  const [period, setPeriod] = useState<Period>('day');
  /** a day inside the shown week / month (starts at the viewed day) */
  const [anchor, setAnchor] = useState<{ day: string; date: string } | null>(null);
  const [custom, setCustom] = useState<{ from: string; to: string }>({ from: '', to: '' });
  const base = anchor?.day === day ? anchor.date : day;
  const range: [string, string] | null =
    period === 'day' || !isYmd(base)
      ? null
      : period === 'custom'
        ? isYmd(custom.from) && isYmd(custom.to) && custom.from <= custom.to
          ? [custom.from, custom.to]
          : null
        : periodRange(period, base);
  const rangeKey = range ? `${range[0]}-${range[1]}` : '';
  const [rangeRes, setRangeRes] = useState<{ key: string; res: RangeResults } | null>(null);
  const [rangeBusy, setRangeBusy] = useState(false);
  const [rangeRev, setRangeRev] = useState(0);
  const reqRef = useRef(0);
  /** the range whose numbers are on screen / a request is running */
  const shownRef = useRef('');
  const flightRef = useRef(false);
  const [rangeAt, setRangeAt] = useState(0);
  useEffect(() => {
    if (!rangeKey) return;
    const [from, to] = rangeKey.split('-');
    const id = ++reqRef.current;
    // an automatic re-read of the same range keeps the shown numbers and says nothing (no "읽는 중…" flicker)
    const silent = shownRef.current === rangeKey;
    if (!silent) setRangeBusy(true);
    flightRef.current = true;
    void window.api
      .getRangeResults(from, to, budget.krw)
      .then((res) => {
        if (id !== reqRef.current) return;
        // a failed automatic re-read keeps the last good numbers (the next one tries again)
        if (silent && !res.ok) return;
        if (res.ok) {
          shownRef.current = rangeKey;
          setRangeAt(Date.now());
        }
        setRangeRes({ key: rangeKey, res });
      })
      .catch((e) => {
        if (id === reqRef.current && !silent) setRangeRes({ key: rangeKey, res: { ok: false, days: [], error: String((e as Error)?.message || e) } });
      })
      .finally(() => {
        if (id === reqRef.current) {
          setRangeBusy(false);
          flightRef.current = false;
        }
      });
  }, [rangeKey, rangeRev, status.conn, budget.krw]);
  // [2026-11-27] automatic refresh (user 2026-11-27): while the live day is inside the shown range, re-read every RANGE_REFRESH_MS
  // (finished days come from the main process's memory, so this reads today's files only). A range of past days does not change
  const rangeLive = !!range && !!status.live && !!status.date && range[0] <= status.date && status.date <= range[1];
  useEffect(() => {
    if (!rangeLive) return;
    const t = setInterval(() => {
      if (!flightRef.current && document.visibilityState !== 'hidden') setRangeRev((n) => n + 1);
    }, RANGE_REFRESH_MS);
    return () => clearInterval(t);
  }, [rangeLive, rangeKey]);
  const rangeDays: DayResults[] | null = range && rangeRes && rangeRes.key === rangeKey && rangeRes.res.ok ? rangeRes.res.days : null;
  const rangeSum = useMemo(() => (rangeDays ? sumResults(rangeDays) : null), [rangeDays]);
  // [2026-11-27] the shown range as a CSV file (the numbers on screen: the costs switch applies)
  const [csvMsg, setCsvMsg] = useState('');
  const exportCsv = async () => {
    if (!range || !rangeDays?.length) return;
    const r = await window.api.saveText(`매매결과_${range[0]}-${range[1]}${net ? '_제세금포함' : ''}.csv`, rangeCsv(rangeDays, net));
    setCsvMsg(r.ok ? `저장했습니다: ${r.path}` : r.canceled ? '' : `저장하지 못했습니다: ${r.error || '오류'}`);
  };
  useEffect(() => setCsvMsg(''), [rangeKey]);
  const pickPeriod = (p: Period) => {
    if (p === 'custom' && !isYmd(custom.from) && isYmd(base)) setCustom({ from: periodRange('month', base)[0], to: base });
    setPeriod(p);
  };
  const realOf = (d: DayResults['real'][TradeStrategy]) => ({ buys: d.buys, sells: d.sells, wins: net ? d.winsNet : d.wins, pnlKrw: net ? d.pnlNet : d.pnlKrw, unknown: d.unknown || 0, turnover: d.turnover, unknownAmount: d.unknownAmount });
  const openDay = (ymd: string) => {
    setPeriod('day');
    if (ymd !== day) void window.api.openDay(ymd);
  };
  // [2026-11-30] (user 2026-11-30 "기간별 결과 표에도 방식별 승률") each cell: P&L, buys / sells and the win rate of its sells (a sell
  // with an unknown result left out, like the method table)
  const cell = (d: { sells: number; pnlKrw: number; buys: number; wins?: number; unknown?: number } | null) => {
    if (!d) return <td className="num muted">읽지 못함</td>;
    if (!d.buys && !d.sells) return <td className="num muted">-</td>;
    const known = d.sells - (d.unknown || 0);
    const wr = d.wins !== undefined && known > 0 ? Math.round((d.wins / known) * 100) : undefined;
    return (
      <td className={`num ${pnlClass(d.sells ? d.pnlKrw : undefined)}`} title={wr !== undefined ? `승률 ${wr}% - ${d.wins}승 ${known - d.wins!}패${d.unknown ? ` (손익 미확인 ${d.unknown}건 제외)` : ''}` : undefined}>
        {d.sells ? fmtKrw(d.pnlKrw) : '-'} <span className="muted small">{d.buys}/{d.sells}</span>
        {wr !== undefined && <span className="range-wr">승률 {wr}%</span>}
      </td>
    );
  };

  const sellLabel = (t: Trade) => {
    const ex = strategyOfTrade(t) !== 'rule' ? sideExitKo(t.reason) : '';
    return ex ? `${TRADE_STRATEGY_SHORT[strategyOfTrade(t)]} ${ex}` : condTitle(conditions, 'sell', t.condKey);
  };
  const isDay = period === 'day';
  const rangeComplete = !!rangeDays?.length && !rangeRes?.res.failed?.length;
  const summary = (strategy: TradeStrategy, mode: Mode): Summary | null => {
    if (mode === 'live') {
      if (isDay) return liveDataKnown ? byStrategy[strategy] : null;
      return rangeComplete && rangeSum ? realOf(rangeSum.real[strategy]) : null;
    }
    if (strategy === 'rule') return null;
    if (isDay) return paperSum[strategy];
    return rangeComplete && rangeSum && rangeDays?.every((d) => d.paper[strategy]) ? paperOf(rangeSum.paper[strategy], net) : null;
  };
  const counts = (d: Summary | null) => d ? `매수 ${fmtInt(d.buys)}건 · 청산 ${fmtInt(d.sells)}건` : '—';
  const rangeRulePaper = useMemo(() => (rangeDays ?? []).flatMap((d) =>
    [...(d.fills?.rulePaper?.normal ?? []), ...(d.fills?.rulePaper?.extended ?? [])].map((t) => rulePaperFees(t, net))), [rangeDays, net]);
  const rangeRuleReal = useMemo(() => (rangeDays ?? []).flatMap((d) =>
    (d.fills?.real ?? []).filter((t) => t.strategy === 'rule' || !t.strategy).map((t) => pricedFill(t, net))), [rangeDays, net]);
  const ruleReal = isDay ? allRows : rangeRuleReal;
  const rulePaper = isDay ? dayRuleFills : rangeRulePaper;
  const ruleSummary = (scope: RuleScope, mode: Mode): Summary | null => {
    if (mode === 'live' && !(isDay ? liveDataKnown : rangeComplete)) return null;
    if (mode === 'paper') {
      if (scope === 'unknown') return null;
      const available = isDay ? dayRuleBooks?.[scope] != null : rangeDays?.some((d) => d.fills?.rulePaper?.[scope] != null);
      if (!available) return null;
    }
    const rows = (mode === 'live' ? ruleReal : rulePaper).filter((t) => (t.strategy === 'rule' || !t.strategy) && (t.ruleVariant ?? 'unknown') === scope);
    return strategySummary(rows).rule;
  };
  const ruleScopes: RuleScope[] = [...RULE_VARIANTS];
  if (ruleReal.some((t) => (t.strategy === 'rule' || !t.strategy) && !t.ruleVariant)) ruleScopes.push('unknown');
  const rangeFills = useMemo(() => {
    if (isDay || !rangeDays) return [];
    return rangeDays.flatMap(({ fills }) => fills ? selectFills(
      fills.real.map((t) => pricedFill(t, net)),
      [...paperOrderRows(fills.paper.edge ?? [], 'edge', budget.krw, net), ...paperOrderRows(fills.paper.vwap ?? [], 'vwap', budget.krw, net), ...(fills.rulePaper?.normal ?? []).map((t) => rulePaperFees(t, net)), ...(fills.rulePaper?.extended ?? []).map((t) => rulePaperFees(t, net))],
      orderMode,
      filter,
    ) : []).filter((t) => filter !== 'rule' || matchesRuleScope(t, ruleScope));
  }, [isDay, rangeDays, net, budget.krw, orderMode, filter, ruleScope]);
  const rawOrderRows = useMemo(() => (isDay ? trades : rangeFills), [isDay, trades, rangeFills]);
  const orderRows = useMemo(
    () => (fillScope === 'completed' ? completedTradeRows(rawOrderRows) : rawOrderRows).slice().sort((a, b) => a.ts - b.ts),
    [fillScope, rawOrderRows],
  );
  /** 통합 내역 is a day's list */
  const unified = unifiedOn && isDay && unifiedReady();
  const liveCompletedCount = useMemo(() => completedTradeRows(allRows).length, [allRows]);
  const missingPaper = orderMode !== 'live' && (isDay
    ? ((filter === 'all' || filter === 'edge') && !paperEdge) || ((filter === 'all' || filter === 'vwap') && !paperVwap) || (filter === 'rule' && (!ruleScope ? !dayRuleBooks?.normal && !dayRuleBooks?.extended : ruleScope === 'unknown' || !dayRuleBooks?.[ruleScope]))
    : !!rangeDays?.some((d) => ((filter === 'all' || filter === 'edge') && !d.paper.edge) || ((filter === 'all' || filter === 'vwap') && !d.paper.vwap)));
  const runRuleReplay = async () => {
    if (!day || ruleRunning) return;
    setRuleRunning(true);
    setRuleError('');
    try {
      const result = await window.api.runRulePaper(day);
      if (result.ok) {
        setRuleRev((n) => n + 1);
        setRangeRev((n) => n + 1);
      } else setRuleError(result.error || '규칙 가상 매매 계산 실패');
    } catch (e) {
      setRuleError(String(e));
    } finally {
      setRuleRunning(false);
    }
  };
  const selectScope = (mode: Mode | 'all', strategy: TradeStrategy | 'all', scope: RuleScope | null = null) => {
    setUnifiedOn(false);
    setRuleScope(scope);
    setOrderMode(mode);
    setFilter(strategy);
  };

  return (
    <div className="trades">
      <div className="strat-sum">
        <div className="strat-bar period">
          <div className="seg" title="결과를 볼 기간">
            {PERIODS.map((p) => (
              <button key={p} type="button" className={period === p ? 'on' : ''} onClick={() => pickPeriod(p)}>
                {PERIOD_KO[p]}
              </button>
            ))}
          </div>
          {(period === 'week' || period === 'month') && isYmd(base) && (
            <>
              <button type="button" className="chip link" onClick={() => setAnchor({ day, date: shiftPeriod(period, base, -1) })}>
                ◀ 이전
              </button>
              <b className="mono">{range ? `${ymdDash(range[0])} ~ ${ymdDash(range[1])}` : ''}</b>
              <button type="button" className="chip link" onClick={() => setAnchor({ day, date: shiftPeriod(period, base, 1) })}>
                다음 ▶
              </button>
              {day && base !== day && (
                <button type="button" className="chip link" title="보고 있는 날짜가 든 기간으로" onClick={() => setAnchor(null)}>
                  {ymdDash(day)} 기준
                </button>
              )}
            </>
          )}
          {period === 'custom' && (
            <>
              <input className="mono ymd" value={custom.from} placeholder="YYYYMMDD" maxLength={8} onChange={(e) => setCustom((c) => ({ ...c, from: e.target.value.replace(/\D/g, '') }))} />
              <span>~</span>
              <input className="mono ymd" value={custom.to} placeholder="YYYYMMDD" maxLength={8} onChange={(e) => setCustom((c) => ({ ...c, to: e.target.value.replace(/\D/g, '') }))} />
              {!range && <span className="badge-warn">날짜 8자리 (시작 ≤ 끝)</span>}
            </>
          )}
          {period === 'day' ? (
            <>
              <span className="muted small">{day ? `${ymdDash(day)} 하루` : ''}</span>
              <button
                type="button"
                className="chip link"
                disabled={!orderRows.length || unified}
                title="선택한 범위의 당일 체결 목록을 CSV 파일로 저장합니다"
                onClick={() =>
                  void window.api
                    .saveText(`매매내역_${day || 'today'}${net ? '_제세금포함' : ''}.csv`, tradesRowsCsv(orderRows, net))
                    .then((r) => setCsvMsg(r.ok ? `저장했습니다: ${r.path}` : r.canceled ? '' : `저장하지 못했습니다: ${r.error || '오류'}`))
                }
              >
                CSV 내보내기
              </button>
              {csvMsg && <span className="muted small">{csvMsg}</span>}
            </>
          ) : (
            <>
              <button type="button" className="chip link" disabled={!range || rangeBusy} onClick={() => setRangeRev((n) => n + 1)}>
                새로 읽기
              </button>
              <span className="muted small">
                {rangeBusy ? '읽는 중…' : rangeDays ? `거래일 ${rangeDays.length}일 (로그가 있는 날)` : ''}
                {!rangeBusy && rangeDays && rangeLive ? ` · 자동 갱신 ${RANGE_REFRESH_MS / 1000}초${rangeAt ? ` (${fmtKstTime(rangeAt)} 기준)` : ''}` : ''}
                {rangeRes && rangeRes.key === rangeKey && rangeRes.res.failed?.length ? ` · 읽지 못한 날 ${rangeRes.res.failed.map(ymdDash).join(', ')}` : ''}
              </span>
              {range && rangeRes && rangeRes.key === rangeKey && !rangeRes.res.ok && <span className="badge-warn">{rangeRes.res.error || '읽지 못했습니다'}</span>}
              <label className="check" title={`손익에서 예상 거래 비용을 뺍니다: ${feeLabel()}`}>
                <input type="checkbox" checked={net} onChange={(e) => setNet(e.target.checked)} /> 제세금 포함
              </label>
              <button
                type="button"
                className="chip link"
                disabled={!rangeDays?.length}
                title="아래 날짜별 표와 합계를 CSV 파일로 저장합니다 (엑셀에서 바로 열림). 저장 위치는 직접 고릅니다"
                onClick={() => void exportCsv()}
              >
                CSV 내보내기
              </button>
              {csvMsg && <span className="muted small">{csvMsg}</span>}
            </>
          )}
        </div>
        <h2 className="comparison-title">전략별 비교</h2>
        <p className="comparison-subtitle">현재 매매 상태 · 선택 기간 거래 집계</p>
        {isDay && (
          <div className="strat-bar">
            <button
              type="button"
              className="chip link"
              disabled={ruleRunning || !status.serverDate || !day || day > status.serverDate || (day === status.serverDate && rulePaperLiveRunning)}
              title={day === status.serverDate && rulePaperLiveRunning ? '오늘 실시간 규칙 가상매매가 실행 중이어서 리플레이 덮어쓰기를 막았습니다.' : undefined}
              onClick={() => void runRuleReplay()}
            >
              {ruleRunning ? '규칙 가상 매매 계산 중…' : 'Normal·Extended 가상 리플레이 계산'}
            </button>
            <span className="muted small">
              {day === status.serverDate && rulePaperLiveRunning
                ? '실시간 규칙 가상매매가 실행 중이라 실시간 장부 대신 별도 리플레이 장부로 계산합니다.'
                : '선택 날짜에 수집된 데이터로 가상 체결을 계산해 별도 리플레이 장부에 저장합니다 (실시간 가상 장부가 있으면 우선 표시).'}
            </span>
            {ruleError && <span className="err-text small" role="status">{ruleError}</span>}
          </div>
        )}
        <div className="comparison-totals">
          {MODES.map((mode) => {
            const strategies = mode === 'live' ? TRADE_STRATEGIES : (['edge', 'vwap'] as const);
            const rows = strategies.map((strategy) => summary(strategy, mode));
            if (mode === 'paper') rows.push(...RULE_VARIANTS.flatMap((scope) => {
              const row = ruleSummary(scope, 'paper');
              return row ? [row] : [];
            }));
            const total = comparisonTotals(rows);
            const known = total ? total.sells - (total.unknown ?? 0) : 0;
            return (
              <div className="comparison-card" key={mode}>
                <strong>{MODE_KO[mode]} 합계</strong>
                <span className="comparison-turnover" title={total?.unknownAmount
                  ? `매수·매도 체결금액 합계 · 금액 미확인 ${fmtInt(total.unknownAmount)}건 제외`
                  : '매수·매도 체결금액 합계'}>
                  총 매매금액 <b>{total && (!total.unknownAmount || total.turnover > 0) ? `${fmtInt(total.turnover)}원${total.unknownAmount ? ' (일부)' : ''}` : '—'}</b>
                </span>
                <span className="comparison-counts">{total ? counts(total) : '매수 — · 청산 —'} · 승률 {total && known > 0 ? `${Math.round(total.wins / known * 100)}%` : '—'}</span>
                <span className="comparison-pnl" title={net ? '실현 손익 · 제세금 포함' : '실현 손익 · 비용 차감 전'}>
                  손익금액 <strong className={pnlClass(total?.pnlKrw)}>{comparisonPnl(total)}</strong>
                </span>
              </div>
            );
          })}
        </div>
        <div className="comparison-grid">
          <table aria-label="전략별 실전·가상 비교">
            <colgroup><col className="comparison-strategy" /><col /><col /></colgroup>
            <thead>
              <tr>
                <th scope="col"><button type="button" className="comparison-filter" onClick={() => selectScope('all', 'all')}>매매 전략</button></th>
                {MODES.map((mode) => <th scope="col" key={mode}><button type="button" className="comparison-filter" aria-pressed={orderMode === mode && filter === 'all'} onClick={() => selectScope(mode, 'all')}>{MODE_KO[mode]}</button></th>)}
              </tr>
            </thead>
            <tbody>
              {[...ruleScopes.map((scope) => ({ strategy: 'rule' as const, scope })),
                { strategy: 'edge' as const, scope: null }, { strategy: 'vwap' as const, scope: null }].map(({ strategy, scope }) => (
                <tr key={scope ?? strategy}>
                  <th scope="row"><button type="button" className="comparison-filter" aria-pressed={filter === strategy && orderMode === 'all' && ruleScope === scope} onClick={() => selectScope('all', strategy, scope)}>{scope ? RULE_LABEL[scope] : TRADE_STRATEGY_KO[strategy]}</button></th>
                  {MODES.map((mode) => {
                    const unit = scope
                      ? scope !== 'unknown'
                        ? units.find((u) => u.key === (mode === 'paper'
                          ? (scope === 'extended' ? 'rule_ext_paper' : 'rule_normal_paper')
                          : (scope === 'extended' ? 'rule_ext' : 'rule_normal')))
                        : undefined
                      : units.find((u) => u.method === strategy && u.mode === mode);
                    const state = scope && mode === 'paper'
                      ? scope === 'unknown'
                        ? { label: '—', tone: 'idle' }
                        : unit && unit.state !== 'unknown'
                          ? comparisonState(unit)
                          : { label: '날짜별 리플레이', tone: 'idle' }
                      : comparisonState(unit, !scope && mode === 'live' ? liveBlock[strategy as 'edge' | 'vwap'] : undefined);
                    const d = scope ? ruleSummary(scope, mode) : summary(strategy, mode);
                    const supported = scope !== 'unknown' || mode === 'live';
                    const content = (
                      <>
                        <span className={`comparison-state ${state.tone}`} title={state.title ?? unit?.stateKo}>{state.label}</span>
                        <span className="comparison-metrics">
                          <span className="comparison-counts">{counts(d)}</span>
                          <strong className={`comparison-pnl ${pnlClass(d?.pnlKrw)}`}>{comparisonPnl(d)}</strong>
                        </span>
                      </>
                    );
                    return (
                      <td key={mode}>
                        {supported ? (
                          <button type="button" className="comparison-cell"
                            aria-label={`${TRADE_STRATEGY_KO[strategy]} ${MODE_KO[mode]} 주문 내역 · ${state.label} · ${counts(d)} · ${comparisonPnl(d)}`}
                            aria-pressed={orderMode === mode && filter === strategy && ruleScope === scope}
                            onClick={() => selectScope(mode, strategy, scope)}>
                            {content}
                          </button>
                        ) : <div className="comparison-cell">{content}</div>}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
          <div className="strat-bar order-filters">
            <strong>주문 내역</strong>
            <div className="seg" role="group" aria-label="주문 내역 모드">
              {(['all', ...MODES] as const).map((mode) => (
                <button type="button" key={mode} aria-pressed={orderMode === mode} className={orderMode === mode ? 'on' : ''} onClick={() => { setUnifiedOn(false); setOrderMode(mode); }}>{MODE_KO[mode]}</button>
              ))}
            </div>
            <div className="seg" role="group" aria-label="주문 내역 전략">
              <button type="button" aria-pressed={filter === 'all'} className={filter === 'all' ? 'on' : ''} onClick={() => selectScope(orderMode, 'all')}>전체{isDay && orderMode === 'live' && liveDataKnown ? ` ${liveCompletedCount}` : ''}</button>
              {TRADE_STRATEGIES.map((strategy) => (
                <button type="button" key={strategy} aria-pressed={filter === strategy} className={filter === strategy ? 'on' : ''} onClick={() => selectScope(orderMode, strategy)}>{TRADE_STRATEGY_SHORT[strategy]}{isDay && orderMode === 'live' && liveDataKnown ? ` ${byStrategy[strategy].sells}` : ''}</button>
              ))}
            </div>
            <div className="seg" role="group" aria-label="주문 내역 범위">
              <button type="button" aria-pressed={!unified && fillScope === 'completed'} className={!unified && fillScope === 'completed' ? 'on' : ''} onClick={() => { setUnifiedOn(false); setFillScope('completed'); }}>청산 완료</button>
              <button type="button" aria-pressed={!unified && fillScope === 'all'} className={!unified && fillScope === 'all' ? 'on' : ''} onClick={() => { setUnifiedOn(false); setFillScope('all'); }}>전체 체결</button>
              {isDay && unifiedReady() && (
                <button type="button" aria-pressed={unified} className={unified ? 'on' : ''} title="봇 주문과 직접(MTS / 주문 창) 주문을 주문 시각순으로 함께 봅니다. 왼쪽의 모드 / 전략 선택은 적용되지 않습니다" onClick={() => setUnifiedOn(true)}>통합 내역</button>
              )}
            </div>
            {orderMode !== 'live' && (filter === 'edge' || filter === 'vwap' || filter === 'rule') && (
              <button type="button" className="chip link" onClick={() => openResults(filter, 'paper')}>가상 매매 탭 →</button>
            )}
          </div>
      </div>
      {unified && <UnifiedTrades day={day} live={!!status.live} snap={daySnap} trades={allTrades} net={net} />}
      {!unified && <div className="table-wrap" aria-label={`매매 결과 내역 (${fillScope === 'completed' ? '청산 완료' : '전체 체결'}) · ${MODE_KO[orderMode]}`}>
        <h4>매매 결과 내역 ({fillScope === 'completed' ? '청산 완료' : '전체 체결'}) · {MODE_KO[orderMode]}{filter === 'rule' && ruleScope ? ` · ${RULE_LABEL[ruleScope]}` : ''}</h4>
        {missingPaper && <p className="muted small">선택한 전략의 가상 장부를 확인할 수 없습니다.</p>}
        <ColReset cols={tradeCols} />
        <table {...colTable(tradeCols, 'grid')}>
          <ColGroup cols={tradeCols} />
          <thead>
            <ColTr cols={tradeCols} head>
              <th>{isDay ? '시각' : '날짜 · 시각'}<ColGrip cols={tradeCols} i={0} /></th>
              <th>종목<ColGrip cols={tradeCols} i={1} /></th>
              <th>방식<ColGrip cols={tradeCols} i={2} /></th>
              <th>구분<ColGrip cols={tradeCols} i={3} /></th>
              <th className="num">가격<ColGrip cols={tradeCols} i={4} /></th>
              <th className="num">수량<ColGrip cols={tradeCols} i={5} /></th>
              <th className="num">금액<ColGrip cols={tradeCols} i={6} /></th>
              <th>매도 조건<ColGrip cols={tradeCols} i={7} /></th>
              <th>사유<ColGrip cols={tradeCols} i={8} /></th>
              <th className="num">손익{net ? ' (순)' : ''}<ColGrip cols={tradeCols} i={9} /></th>
              <th className="num">수익률{net ? ' (순)' : ''}<ColGrip cols={tradeCols} i={10} /></th>
            </ColTr>
          </thead>
          <tbody>
            {orderRows.length > 0 &&
              (() => {
                const buysCount = orderRows.filter((t) => t.side === 'BUY').length;
                const sellsList = orderRows.filter((t) => t.side === 'SELL');
                const buyAmt = fillScope === 'completed'
                  ? orderRows.reduce((a, t) => a + (Number.isFinite(t.buyPrice as number) && (t.buyPrice as number) > 0 && hasFilledQuantity(t) ? (t.buyPrice as number) * t.qty : 0), 0)
                  : orderRows.filter((t) => t.side === 'BUY').reduce((a, t) => a + (fillAmount(t) ?? 0), 0);
                const sellAmt = sellsList.reduce((a, t) => a + (fillAmount(t) ?? 0), 0);
                const missingAmount = orderRows.some((t) => fillAmount(t) === undefined);
                const known = sellsList.filter((t) => Number.isFinite(t.pnlKrw as number));
                const pnl = known.reduce((a, t) => a + (t.pnlKrw as number), 0);
                const rated = sellsList.filter((t) => Number.isFinite(t.pnlPct as number));
                const mean = rated.length ? rated.reduce((a, t) => a + (t.pnlPct as number), 0) / rated.length : undefined;
                const win = known.filter((t) => (t.pnlKrw as number) > 0).length;
                const lose = known.filter((t) => (t.pnlKrw as number) < 0).length;
                return (
                  <ColTr cols={tradeCols} className="row-total nohover" title={`아래 내역의 합계${net ? ' (제세금 포함)' : ''} - 손익 = 실현 손익 합, 수익률 = 청산 거래당 평균`}>
                    <td>합계</td>
                    <td>
                      {fillScope === 'completed' ? `청산 ${orderRows.length}건` : `매수 ${buysCount} · 매도 ${sellsList.length}`}
                    </td>
                    <td />
                    <td>
                      이익 {win} / 손실 {lose}<br />승률 {known.length ? Math.round(win / known.length * 100) + '%' : '—'}
                    </td>
                    <td />
                    <td />
                    <td className="num" title={fillScope === 'completed' ? '청산 체결금액 합계 (매수금액 · 매도금액)' : '전체 체결금액 합계 (매수금액 + 매도금액)'}>
                      {fmtInt(fillScope === 'completed' ? sellAmt : buyAmt + sellAmt)}{missingAmount ? ' (일부)' : ''}
                      <br /><small>{buyAmt > 0 ? <><span className="gain">매수 {fmtInt(buyAmt)}</span> · </> : null}<span className="loss">매도 {fmtInt(sellAmt)}</span></small>
                    </td>
                    <td />
                    <td />
                    <td className={`num ${pnlClass(known.length ? pnl : undefined)}`}>{known.length ? fmtKrw(pnl) : '-'}</td>
                    <td className={`num ${pnlClass(mean)}`} title="청산 거래당 평균 수익률">
                      {mean !== undefined ? `평균 ${fmtPct(mean)}` : '-'}
                    </td>
                  </ColTr>
                );
              })()}
            {orderRows.map((t, i) => (
              <ColTr cols={tradeCols}
                key={i}
                title={t.raw}
                onClick={isDay ? () => {
                  select(t.code);
                  syncCode(t.code);
                  if (!staysHere()) setTab('timeline');
                } : undefined}
              >
                <td className="mono">{!isDay && new Date(t.ts + 9 * 3600000).toISOString().slice(0, 10) + ' '}{fmtKstTime(t.ts)}</td>
                <td>
                  {t.code} {t.name} <NxtTag code={t.code} />
                </td>
                <td>
                  <span className={`tag strat-${strategyOfTrade(t)}`}>{t.ruleVariant === 'normal' ? 'Normal' : t.ruleVariant === 'extended' ? 'Extended' : TRADE_STRATEGY_SHORT[strategyOfTrade(t)]}</span>
                </td>
                <td>{`${t.paper ? '가상' : '실전'} · ${t.side === 'BUY' ? '매수' : '매도'}${t.paperSource === 'live' ? ' · 실시간' : t.paperSource === 'replay' ? ' · 리플레이' : ''}`}</td>
                <td className="num" title={[t.approx ? '이 주문은 그날 로그에 체결 기록 블록이 없어 주문 접수 / 체결 확인 줄로 만든 행입니다' : '', Number.isFinite(t.buyPrice) && (t.buyPrice as number) > 0 ? `매수가 ${fmtInt(t.buyPrice)}${t.buyTs ? ` (${fmtKstTime(t.buyTs)})` : ''}` : ''].filter(Boolean).join(' · ') || undefined}>
                  {t.approx ? '≈ ' : ''}
                  {fmtInt(t.price)}
                  {Number.isFinite(t.buyPrice) && (t.buyPrice as number) > 0 && <><br /><small className="muted">매수 {fmtInt(t.buyPrice)}</small></>}
                </td>
                <td className="num">{fmtInt(t.qty)}</td>
                <td className={`num ${t.side === 'BUY' ? 'gain' : 'loss'}`}>{fmtInt(fillAmount(t))}</td>
                <td>{t.side === 'SELL' && !t.paper ? sellLabel(t) : ''}</td>
                {(() => {
                  const rd = reasonDoc(t.reason, strategyOfTrade(t), sellConds);
                  const tg = rd?.targets[0];
                  return (
                    <td
                      className={`reason${tg ? ' has-setting' : ''}`}
                      title={rd ? [t.reason, rd.text, tg ? `더블클릭: 설정 열기 - ${rd.targets.map(targetLabel).join(', ')}` : ''].filter(Boolean).join('\n') : undefined}
                      onDoubleClick={tg ? (e) => { e.stopPropagation(); focusSetting(tg); } : undefined}
                    >
                      <span className="mono">{t.reason}</span>
                      {rd && <div className="reason-doc">{rd.text}</div>}
                    </td>
                  );
                })()}
                <td className={`num ${pnlClass(t.pnlKrw)}`}>{t.side === 'SELL' ? fmtKrw(t.pnlKrw) : ''}</td>
                <td className={`num ${pnlClass(t.pnlPct)}`}>{t.side === 'SELL' ? fmtPct(t.pnlPct) : ''}</td>
              </ColTr>
            ))}
            {!orderRows.length && (
              <ColTr cols={tradeCols}>
                <td colSpan={11} className="muted center">
                  {!isDay && rangeBusy ? '읽는 중…' : missingPaper || (isDay ? orderMode !== 'paper' && !liveDataKnown : !rangeDays) ? '—' : fillScope === 'completed' ? '청산 완료된 매매 내역이 없습니다.' : '체결된 매매 내역이 없습니다.'}
                </td>
              </ColTr>
            )}
          </tbody>
        </table>
      </div>}
      {period !== 'day' && (
        <div className="table-wrap range-days">
          <ColReset cols={rangeCols} />
          <table {...colTable(rangeCols, 'grid')}>
            <ColGroup cols={rangeCols} />
            <thead>
              <ColTr cols={rangeCols} head>
                <th>날짜<ColGrip cols={rangeCols} i={0} /></th>
                <th className="num">규칙 (실제)<ColGrip cols={rangeCols} i={1} /></th>
                <th className="num">Edge AI (실제)<ColGrip cols={rangeCols} i={2} /></th>
                <th className="num">Edge AI (가상)<ColGrip cols={rangeCols} i={3} /></th>
                <th className="num">VWAP (실제)<ColGrip cols={rangeCols} i={4} /></th>
                <th className="num">VWAP (가상)<ColGrip cols={rangeCols} i={5} /></th>
                <th className="num" title="규칙 + Edge AI + VWAP 의 실제 매매 손익">실제 합계<ColGrip cols={rangeCols} i={6} /></th>
              </ColTr>
            </thead>
            <tbody>
              {(rangeDays || []).map((d) => {
                const r = { rule: realOf(d.real.rule), edge: realOf(d.real.edge), vwap: realOf(d.real.vwap) };
                const tot = sumReal(r);
                return (
                  <ColTr cols={rangeCols} key={d.date} className={d.date === day ? 'sel' : ''} title="누르면 이 날짜를 열어 일간 내역을 봅니다" onClick={() => openDay(d.date)}>
                    <td className="mono">{ymdDash(d.date)}</td>
                    {cell(r.rule)}
                    {cell(r.edge)}
                    {cell(paperOf(d.paper.edge, net))}
                    {cell(r.vwap)}
                    {cell(paperOf(d.paper.vwap, net))}
                    {cell(tot)}
                  </ColTr>
                );
              })}
              {rangeDays && rangeSum && rangeDays.length > 0 && (() => {
                const r = { rule: realOf(rangeSum.real.rule), edge: realOf(rangeSum.real.edge), vwap: realOf(rangeSum.real.vwap) };
                const tot = sumReal(r);
                return (
                  <ColTr cols={rangeCols} className="total">
                    <td>
                      <b>합계</b>
                    </td>
                    {cell(r.rule)}
                    {cell(r.edge)}
                    {cell(paperOf(rangeSum.paper.edge, net))}
                    {cell(r.vwap)}
                    {cell(paperOf(rangeSum.paper.vwap, net))}
                    {cell(tot)}
                  </ColTr>
                );
              })()}
              {(!rangeDays || !rangeDays.length) && (
                <ColTr cols={rangeCols}>
                  <td colSpan={7} className="muted center">
                    {rangeBusy ? '읽는 중…' : !range ? '기간을 정해 주세요.' : rangeDays ? '이 기간에 로그가 있는 날이 없습니다.' : '불러오지 못했습니다.'}
                  </td>
                </ColTr>
              )}
            </tbody>
          </table>
          <p className="muted small">칸 = 손익 · 매수 / 매도(청산) 건수. 실제 = 로그의 실현 손익{net ? ' (제세금 포함)' : ''}, 가상 = 1회 매수 상한 금액으로 샀다고 본 손익{net ? ' (제세금 포함)' : ' (비용 차감 전)'}. 날짜를 누르면 그날 내역을 엽니다.</p>
        </div>
      )}
      {period === 'day' && (<>
      <div className="kpis">
        {/* [2026-11-30] (user 2026-11-30) each card also per method (the methods with fills shown), in the method's colour */}
        <div className="kpi">
          <span>매도 건수</span>
          <b>{sells.length}건</b>
          <KpiBy rows={kpis} v={(k) => `${k.sells}건`} />
        </div>
        <div className="kpi">
          <span>실현 손익 합계{net ? ' (제세금 포함)' : ''}</span>
          <b className={pnlClass(total)}>{fmtKrw(total)}</b>
          <KpiBy rows={kpis} v={(k) => (k.known ? <span className={pnlClass(k.pnl)}>{fmtKrw(k.pnl)}</span> : '-')} />
        </div>
        <div className="kpi">
          <span>승률</span>
          {/* [2026-12-08] (user 2026-12-08) rate and 승/패 on one line, so the method list lines up with the other cards */}
          <b className="kpi-line">
            {knownSells ? `${Math.round((wins / knownSells) * 100)}%` : '-'}
            <small>
              {wins}승 {knownSells - wins}패
              {sells.length > knownSells ? ` · 미확인 ${sells.length - knownSells}` : ''}
            </small>
          </b>
          <KpiBy rows={kpis} v={(k) => (k.known ? `${Math.round((k.wins / k.known) * 100)}% (${k.wins}승 ${k.known - k.wins}패)` : '-')} />
        </div>
        <div className="kpi">
          <span>매수 건수</span>
          <b>{trades.length - sells.length}건</b>
          <KpiBy rows={kpis} v={(k) => `${k.buys}건`} />
        </div>
        <label className="check fee-switch" title={`손익에서 예상 거래 비용을 뺍니다: ${feeLabel()} (봇 설정 r001과 같은 비율). 로그의 수익금액은 비용 전 금액입니다`}>
          <input type="checkbox" checked={net} onChange={(e) => setNet(e.target.checked)} /> 제세금 포함
        </label>
      </div>
      <div className="trade-charts">
        <div className="panel">
          <div className="cum-head">
            <h4>누적 실현 손익 (원{net ? ', 제세금 포함' : ''})</h4>
            {/* [2026-11-30] legend = the methods' totals; a click hides / shows the line */}
            {lastCum && (
              <span className="cum-legend">
                {cumLines.map((l) => {
                  const v = lastCum[l.key as keyof typeof lastCum] as number;
                  const off = cumOff.includes(l.key);
                  return (
                    <button
                      key={l.key}
                      type="button"
                      className={off ? 'off' : ''}
                      title={off ? '눌러서 선 보이기' : '눌러서 선 숨기기'}
                      onClick={() => setCumOff((cur) => (cur.includes(l.key) ? cur.filter((k) => k !== l.key) : [...cur, l.key]))}
                    >
                      <i style={{ background: l.color }} />
                      {l.label} <b className={pnlClass(v)}>{fmtKrw(v)}</b>
                    </button>
                  );
                })}
              </span>
            )}
          </div>
          <div className="chart-mid">
            {cum.length === 0 ? (
              <div className="empty small">매도 없음</div>
            ) : (
              <ResponsiveContainer>
                <LineChart data={cum} margin={{ top: 12, right: 24, bottom: 4, left: 8 }}>
                  <CartesianGrid stroke="var(--grid)" vertical={false} />
                  <XAxis type="number" dataKey="x" domain={['dataMin', 'dataMax']} scale="time" tickFormatter={(v) => fmtKstTime(v).slice(0, 5)} stroke="var(--text-3)" fontSize={11} />
                  <YAxis tickFormatter={(v) => fmtInt(v)} stroke="var(--text-3)" fontSize={11} width={70} />
                  <ReferenceLine y={0} stroke="var(--text-3)" />
                  <Tooltip
                    isAnimationActive={false}
                    content={({ active, payload }) =>
                      active && payload?.length ? (
                        <div className="tip">
                          <b>{fmtKstTime(payload[0].payload.x)}</b> 누적 {fmtKrw(payload[0].payload.total)}
                          {cumRes.methods.length > 1 && (
                            <div className="muted">{cumRes.methods.map((m) => `${TRADE_STRATEGY_KO[m]} ${fmtKrw(payload[0].payload[m])}`).join(' · ')}</div>
                          )}
                          {payload[0].payload.t && <div>
                            [{TRADE_STRATEGY_KO[strategyOfTrade(payload[0].payload.t)]}] {payload[0].payload.t.code} {payload[0].payload.t.name} {fmtKrw(payload[0].payload.t.pnlKrw)} · {payload[0].payload.t.reason}
                          </div>}
                        </div>
                      ) : null
                    }
                  />
                  {cumLines
                    .filter((l) => !cumOff.includes(l.key))
                    .map((l) => (
                      <Line
                        key={l.key}
                        type="stepAfter"
                        dataKey={l.key}
                        stroke={l.color}
                        strokeWidth={l.w}
                        // a method's dot only where that method sold (the total: every sell)
                        dot={(p: { cx?: number; cy?: number; payload?: CumPoint; index?: number }) => {
                          const t = p.payload?.t;
                          const mine = t && (l.key === 'total' || strategyOfTrade(t) === l.key);
                          return mine ? <circle key={`${l.key}${p.index}`} cx={p.cx} cy={p.cy} r={l.key === 'total' ? 4 : 3.5} stroke={l.color} strokeWidth={2} fill="var(--surface)" /> : <g key={`${l.key}${p.index}`} />;
                        }}
                        isAnimationActive={false}
                      />
                    ))}
                </LineChart>
              </ResponsiveContainer>
            )}
          </div>
        </div>
        <div className="panel">
          <h4>매도 조건별 손익 합계 (원{net ? ', 제세금 포함' : ''})</h4>
          {/* [2026-11-30] at least 24 px per row: more rows (method totals) make the box taller instead of squeezing the labels */}
          <div className="chart-mid" style={{ height: Math.max(260, byCond.length * 24 + 40) }}>
            {byCond.length === 0 ? (
              <div className="empty small">매도 없음</div>
            ) : (
              <ResponsiveContainer>
                <BarChart data={byCond} layout="vertical" margin={{ top: 8, right: 16, bottom: 4, left: 8 }} barCategoryGap={6}>
                  <CartesianGrid stroke="var(--grid)" horizontal={false} />
                  <XAxis type="number" domain={condDomain(byCond.map((e) => e.sum))} tickFormatter={(v) => fmtInt(v)} stroke="var(--text-3)" fontSize={11} />
                  <YAxis type="category" dataKey="key" width={170} stroke="var(--text-3)" fontSize={11} interval={0} tick={condTick(byCond)} />
                  <ReferenceLine x={0} stroke="var(--text-3)" />
                  <Tooltip
                    isAnimationActive={false}
                    cursor={{ fill: 'var(--hover)' }}
                    content={({ active, payload }) =>
                      active && payload?.length ? (
                        <div className="tip">
                          <b>{payload[0].payload.label}</b> {payload[0].payload.n}건 · {fmtKrw(payload[0].payload.sum)}
                        </div>
                      ) : null
                    }
                  />
                  <Bar dataKey="sum" radius={4} isAnimationActive={false}>
                    {byCond.map((e) => (
                      // a method's total row: the method's colour around a lighter bar
                      <Cell key={e.key} fill={e.sum >= 0 ? 'var(--gain)' : 'var(--loss)'} fillOpacity={e.total ? 0.45 : 1} stroke={e.total ? CUM_COLOR[e.m] : undefined} strokeWidth={e.total ? 2 : 0} />
                    ))}
                    {/* [2026-11-30] fix: a loss's amount sat over the axis labels - it goes outside the bar's left end, a gain's
                        outside its right end (the axis leaves room on each side: condDomain) */}
                    <LabelList dataKey="sum" content={condBarLabel} />
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            )}
          </div>
        </div>
      </div>
      {vwapBands.length > 0 && (
        <>
          <h4>VWAP 실제 매매 - Edge AI 확률 구간별 ({vwapBands.reduce((a, b) => a + b.n, 0)} / {vwapSells.length}건)</h4>
          <ProbBandTable
            bands={vwapBands}
            cut={vwapEdge.thr}
            krwOf={(x) => (Number.isFinite(x.t.pnlKrw as number) ? (x.t.pnlKrw as number) : undefined)}
            labels={{ wins: '이익 / 손실', winRate: '승률', mean: `평균 ${net ? '순수익률' : '수익률'}`, krw: net ? '순손익' : '손익' }}
            krwTip="매도 체결의 실현 손익 합계"
            edgeNote
          />
        </>
      )}
      </>)}
    </div>
  );
}

/** [2026-11-30] axis span of the per-condition bars: room for the amount label outside each side that has bars, scaled to the
 *  sums (0 moves with them) so a loss's label does not run into the condition names and a gain's not off the right edge */
export function condDomain(sums: number[]): [number, number] {
  const lo = Math.min(0, ...sums);
  const hi = Math.max(0, ...sums);
  const pad = (hi - lo || 1) * 0.3;
  return [lo < 0 ? lo - pad : 0, hi > 0 ? hi + pad : lo < 0 ? pad * 0.2 : 1];
}

/** [2026-11-30] the real methods of a day / range added up (실제 합계 column, with its wins for the win rate) */
type RealCell = { buys: number; sells: number; wins: number; pnlKrw: number; unknown: number };
function sumReal(r: Record<TradeStrategy, RealCell>): RealCell {
  const v = Object.values(r);
  const add = (k: keyof RealCell) => v.reduce((a, x) => a + x[k], 0);
  return { buys: add('buys'), sells: add('sells'), wins: add('wins'), pnlKrw: add('pnlKrw'), unknown: add('unknown') };
}

/** [2026-11-30] a KPI card's per-method lines: "● VWAP 25건" (method colour) - nothing when no method traded */
function KpiBy({ rows, v }: { rows: MethodKpi[]; v: (k: MethodKpi) => ReactNode }) {
  if (!rows.length) return null;
  return (
    <ul className="kpi-by">
      {rows.map((k) => (
        <li key={k.m}>
          <i style={{ background: CUM_COLOR[k.m] }} />
          <span>{TRADE_STRATEGY_KO[k.m]}</span>
          <em>{v(k)}</em>
        </li>
      ))}
    </ul>
  );
}

/** [2026-11-30] y tick of the per-condition bars: the row's label cut to the axis width (full text on hover), a method's total
 *  row bold in the method's colour, the other rows indented under it */
function condTick(rows: { key: string; label: string; m: TradeStrategy; total?: boolean }[]) {
  const grouped = rows.some((r) => r.total);
  return (p: { x?: number | string; y?: number | string; payload?: { value?: string } }) => {
    const r = rows.find((e) => e.key === p.payload?.value);
    if (!r) return <g />;
    const max = grouped && !r.total ? 150 : 162;
    let s = r.label;
    if (textWidth(s) > max) {
      while (s.length > 1 && textWidth(s + '…') > max) s = s.slice(0, -1);
      s += '…';
    }
    return (
      <text x={Number(p.x) - 6} y={Number(p.y)} dy={4} textAnchor="end" fontSize={11} fontWeight={r.total ? 700 : 400} fill={r.total ? CUM_COLOR[r.m] : 'var(--text-2)'}>
        <title>{r.label}</title>
        {s}
      </text>
    );
  };
}

/** the amount just outside the bar's end: left of a loss bar, right of a gain bar */
function condBarLabel(p: { x?: number | string; y?: number | string; width?: number | string; height?: number | string; value?: number | string }) {
  const x = Number(p.x) || 0;
  const w = Number(p.width) || 0;
  const v = Number(p.value);
  if (!Number.isFinite(v)) return null;
  const left = Math.min(x, x + w);
  const right = Math.max(x, x + w);
  const neg = v < 0;
  return (
    <text x={neg ? left - 5 : right + 5} y={(Number(p.y) || 0) + (Number(p.height) || 0) / 2} dy={4} textAnchor={neg ? 'end' : 'start'} fill="var(--text-2)" fontSize={11}>
      {fmtKrw(v)}
    </text>
  );
}