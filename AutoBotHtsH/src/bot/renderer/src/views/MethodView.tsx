/*
 * Update log
 * - [2026-12-25] type=fix - (Antigravity agy1 P2 / P3) a method asked for (sidebar, another page) that does not run now says why
 *   종합 현황 is shown; the VRM texts name what the AutoBotH window really has (staysHere() false: no watchlist tabs / other
 *   windows - the VRM list's own additions are AutoBotHtsH's watchlist VRM tab, a row opens the timeline)
 * - [2026-12-25] type=feat - (user 2026-12-25: AutoBotH 사이드바에 VRM 매매) the VRM view is the store's methodTab 'vrm' (was a state
 *   of this page): the AutoBotH sidebar opens it; shown while VRM runs, else 종합 현황 (as a method with nothing running). 전체 현황
 *   in the sidebar now also leaves a VRM view opened from the overview (the same methodTab 'all' did not reset the old state)
 * - [2026-12-24] type=feat owner=claude - (user "설정위치 값 앱에서 설정 가능하도록") Edge AI "매매 설정 & 규칙" 에 실행 중인 정규장
 *   매수 시간 (r022 상태 entry_window = r001 EDGE_ENTRY_START / _END, 세부 설정 > 매수 시간 에서 변경)
 * - [2026-12-13] type=fix - (user A plan, Codex 13th re-review) bot running / stopped / not known from botRunningOf (shared/strategy),
 *   the same reading as the summary: a status without its running field is the running bot's (was: !!status.running = stopped)
 * - [2026-12-12] type=feat - (user) Edge AI exits: the paper buys' fixed tp / sl (status label, server EDGE_PAPER_EXIT_*) next to the
 *   live orders' learned label
 * - [2026-12-12] type=feat - (user) Edge AI exits: the paper trailing rule (status trail) next to the live orders' learned label
 * - [2026-12-06] type=feat - Edge AI 청산 = 모델 라벨(서버 g062 선택, 학습 값) 표시 - 앱의 수동 값 삭제 (user 2026-12-06)
 * - [2026-12-01] type=perf - storing a method target list = ctlSet { quick } (user 2026-12-01)
 * - [2026-11-27] type=feat - "매매 방식 현황" (user 2026-11-27: which symbols does the VWAP trade look at; one place per trading method
 *   for its symbols, their state and the results; plan reviewed with Codex). Display only: rows come from shared/methodBoard
 * - [2026-11-27] type=feat - On / off on this page through the control tab's own handlers (components/useMethodSwitch)
 * - [2026-11-27] type=feat - Dashboard (user mock-up + guide 2026-11-27, Codex review): tabs 전체 현황 / 규칙 / Edge AI / VWAP; five
 *   unit cards (규칙, Edge AI 가상 · 실전, VWAP 가상 · 실전) with the STORED switch and the RUNNING bot's state apart
 *   (shared/methodUnits); 전체 현황 = summary (real and paper never added together) + one row per symbol with every method's
 *   last record; a method tab = left panel (basic info, the conditions / exits / limits the app can read, today's result) + the
 *   symbol table + fills; a recent-record line at the bottom. Per-method target symbols (server RULE_ / EDGE_ / VWAP_TARGET_CODES)
 *   are picked on the method's table and stored through r016 (after a restart). Nothing is judged here and nothing the app
 *   cannot read is shown (no strategy version names, no "conditions met n/m", no measured values per condition). Controls are
 *   locked while a past day / replay is shown.
 * - [2026-11-27] type=feat - 대상 구성 card on a method tab (components/TargetCompose): the composition from the scan, its edits and apply
 * - [2026-11-29] type=feat - status only (user 2026-11-28): six unit tiles (규칙 Normal · Extended, Edge AI 가상 · 실전, VWAP 가상 ·
 *   실전) beside a 종합 현황 tile; the on / off switches and the method tabs are gone (the switches are on the control tab now -
 *   useMethodSwitch.setUnit). 모드 / 상태 / 대상 / 오늘 / 기록 are ONE common panel that follows the tile picked: a unit's own
 *   values, or for 종합 현황 the day's totals of the six (real and paper never added together). The day's rule records belong to
 *   the rule unit in use (methodUnits.activeRuleUnit) - the other rule tile says so instead of repeating the numbers.
 * - [2026-11-30] type=feat - "제세금 포함" (user 2026-11-30, like 보유 현황 / 매매 결과 - the same stored switch): the realized P&L of the
 *   summary, the symbol rows, the fills, the day's result and the recent-record line are net of the estimated costs when on
 *   (shared/fees netTrades)
 * - [2026-12-21] type=feat - (user picture "매매방식 종합현황") the page laid out like the picture, in the app's colours: a header
 *   (title · time · 제세금 포함 · 제어 · 매매 결과), one card per method (종합 현황 with a running ring, 규칙 / Edge AI / VWAP with
 *   their 가상 / 실전 tiles, VRM status), a banner of the tile picked (× = 종합 현황) and the detail in three columns: 기본 정보 &
 *   규칙 · 매수 판정 프로세스 (the steps, and where the picked symbol stopped) · 감시 대상 종목 현황
 * - [2026-11-30] type=fix - the last-judged-bar read is kept while the same key is shown (a slow read was dropped whenever the next
 *   refresh came first), one read at a time
 */

import { createContext, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { useStore } from '../store';
import { ColGrip, ColGroup, ColReset, colTable, useColWidths, type ColWidths, ColTr } from '../components/useColWidths';
import { PriceTag } from '../components/PriceTag';
import { NxtMark } from '../components/NxtTag';
import { TargetCompose } from '../components/TargetCompose';
import { condTitle, fmtInt, fmtKrw, pnlClass } from '../lib';
import { feeLabel, netTrades } from '../../../shared/fees';
import { fmtKstTime } from '../../../shared/time';
import { peek, put } from '../dataCache';
import { showCode, staysHere, syncCode } from '../showCode';
import { reasonKo } from '../../../shared/reasonKo';
import { TRADE_STRATEGIES, TRADE_STRATEGY_KO, TRADE_STRATEGY_SHORT, botRunningOf, strategyModeKo, strategyModes, strategyOfTrade, strategySummary, sideExitKo, type TradeStrategy } from '../../../shared/strategy';
import { blockReasonKo, stageResult, STAGE_ROWS, type SideStrategy } from '../../../shared/strategyEvents';
import { useVrmBoard } from '../components/VrmBoardCard';
import type { VrmBoard } from '../../../shared/vrm';
import type { RuleVariant } from '../../../shared/paper';
import { splitRuleText } from '../../../shared/edgePlan';
import type { StrategyEvalRowX } from '../../../shared/sideTimeline';
import {
  EDGE_LIVE_LIMIT_KINDS,
  EDGE_LIVE_LIMIT_KO,
  EDGE_LIVE_LIMIT_UNIT,
  EDGE_BASIS_VIEW_KO,
  edgeExitLearnedText,
  paperFixedExitText,
  trailRuleText,
  edgeLiveSummaryText,
  parseEdgeLiveSummary,
  parseVwapLiveSummary,
  type EdgeModelInfo,
  type PaperExitState,
  type PaperStatus,
  type PaperTrade,
} from '../../../shared/paper';
import { METHOD_FILTER_KO, METHOD_SRC_KO, filterMethodRows, methodRows, methodTotals, type MethodRow, type MethodRowFilter, type MethodTotals } from '../../../shared/methodBoard';
import { METHOD_TARGET_KEYS, RULE_PAPER_UNIT, RULE_UNIT, UNIT_KO, UNIT_METHOD, UNIT_MODE, UNIT_SHORT, UNIT_TAG, UNIT_VARIANT, activeRuleUnit, viewUnitOf, runningUnitsKo, targetListToStore, targetsInUse, targetsKo, unitInfos, type UnitInfo, type UnitKey, BLOCK_NOTE_FRESH_MS, liveNotes, runNotes, runStartMs } from '../../../shared/methodUnits';

const REFRESH_MS = 15000;
/** [2026-12-21] a rule tile without records of its own: the symbol and its target marks, no records / counts / holdings */
const unitBlank = (r: MethodRow): MethodRow => ({
  ...r,
  state: '기록 없음',
  stateKind: 'none',
  stateSrc: '',
  stateTs: undefined,
  stateMode: undefined,
  stateRaw: undefined,
  evals: 0,
  signals: 0,
  orders: 0,
  holdQty: undefined,
  holdAvg: undefined,
  holdPnlPct: undefined,
  holdTs: undefined,
  lastSellTs: undefined,
  holdExitAt: undefined,
  paperEntry: undefined,
  buys: 0,
  sells: 0,
  buyQty: 0,
  sellQty: 0,
  buyAmt: 0,
  realizedKrw: 0,
  paperBuys: 0,
  paperSells: 0,
  paperNetPct: 0,
});
const FILTERS: MethodRowFilter[] = ['all', 'target', 'recorded', 'active', 'holding'];
const TARGET_NOTE: Record<TradeStrategy, string> = {
  rule: '규칙 매매는 r003 이 감시하는 종목(r004 감시목록)을 조건 순서대로 평가합니다.',
  edge: 'Edge AI 매매는 감시 종목을 평가합니다. 가상 매매는 틱 수집기 종목도 함께 봅니다 (실제 주문은 감시 종목만).',
  vwap: 'VWAP 매매는 규칙 매매와 같은 감시 종목(r004 감시목록)을 1분봉마다 평가합니다. ETF · ETN 제외 등은 봇이 적용합니다.',
};
type EvalRes = { key: string; last: Record<string, StrategyEvalRowX>; count: Record<string, number>; total: number };
type PaperRes = { day: string; ok: boolean; trades: PaperTrade[] };
type StatusRes = { day: string; ok: boolean; status: PaperStatus | null };
type SideData = { evals: EvalRes | null; paperTrades: PaperTrade[] | undefined; pst: PaperStatus | null };
type AllFilter = 'all' | 'watch' | 'traded' | 'holding';
const ALL_FILTER_KO: Record<AllFilter, string> = { all: '전체', watch: '감시', traded: '체결', holding: '보유' };
type Go = (code: string, m: TradeStrategy | 'auto') => void;

/** [2026-11-28, Codex review] the day the page shows: "오늘" only on the live day, else its date (a past day is not today) */
const DayCtx = createContext('오늘');

const sp = (v: number) => `${v > 0 ? '+' : ''}${v.toFixed(2)}%`;
const ymd = (d: string | undefined) => (d ? `${d.slice(0, 4)}-${d.slice(4, 6)}-${d.slice(6, 8)}` : '');

/** the bot's files of one side strategy for the day: last judged bar per symbol (trace), paper trades, paper runner status.
 *  Re-read at most every REFRESH_MS on the live day; the paper files are the day's last state and are not read in replay */
function useSideData(side: SideStrategy, day: string | undefined, replayX: number | null, tick: number, hostKey: string): SideData {
  const key = day ? `${hostKey}/${day}/${side}/${replayX ?? ''}` : '';
  const book = side === 'edge' ? 'edge_all' : side;   // [2026-12-31] both Edge AI books (60-tick + 1-minute) run together
  const [evalRes, setEvalRes] = useState<EvalRes | null>(null);
  const [paperRes, setPaperRes] = useState<(PaperRes & { key: string }) | null>(null);
  const [stRes, setStRes] = useState<(StatusRes & { key: string }) | null>(null);
  // [2026-11-30] fix: an answer is kept while the page still shows the same key (keyRef) - a slow trace read (it waits behind the
  // price reads in the main process) was dropped whenever the next refresh came first. One read per key at a time
  const keyRef = useRef(key);
  keyRef.current = key;
  const evalBusy = useRef('');
  useEffect(() => {
    if (!day) return;
    let alive = true;
    const k = key;
    if (evalBusy.current !== k) {
      evalBusy.current = k;
      void window.api
        .getStrategyEvalLatest(day, book, replayX)
        .then((r) => {
          if (keyRef.current === k) setEvalRes(r.ok ? { key: k, last: r.last, count: r.count, total: r.total } : null);
        })
        .finally(() => {
          if (evalBusy.current === k) evalBusy.current = '';
        });
    }
    if (replayX !== null) return () => void (alive = false);
    const pk = `paper:${book}:${day}`;
    const kept = peek<PaperRes>(pk);
    if (kept?.ok) setPaperRes({ key: k, ...kept });
    void window.api.getPaper(day, book).then((r) => {
      if (r.ok) put(pk, { day, ...r });
      if (alive && r.ok) setPaperRes({ key: k, day, ...r });
    });
    const sk = `paperStatus:${book}:${day}`;
    const keptS = peek<StatusRes>(sk);
    if (keptS?.ok) setStRes({ key: k, ...keptS });
    void window.api.getPaperStatus(day, book).then((r) => {
      if (r.ok) put(sk, { day, ...r });
      if (alive && r.ok) setStRes({ key: k, day, ...r });
    });
    return () => {
      alive = false;
    };
  }, [key, tick]); // eslint-disable-line react-hooks/exhaustive-deps
  return {
    evals: evalRes && evalRes.key === key ? evalRes : null,
    paperTrades: replayX === null && paperRes && paperRes.key === key ? paperRes.trades : undefined,
    pst: replayX === null && stRes && stRes.key === key ? stRes.status : null,
  };
}

export function MethodView() {
  const tab = useStore((s) => s.methodTab);
  const setTabM = useStore((s) => s.setMethodTab);
  const snap = useStore((s) => s.snapshot);
  const status = useStore((s) => s.status);
  const control = useStore((s) => s.control);
  const conditions = useStore((s) => s.conditions);
  const select = useStore((s) => s.select);
  const setTab = useStore((s) => s.setTab);
  const setTimelineMethod = useStore((s) => s.setTimelineMethod);
  const openResults = useStore((s) => s.openResults);
  const selected = useStore((s) => s.selected);
  const bumpHistory = useStore((s) => s.bumpHistory);
  const cols = useColWidths('autoboth.cols.methodCols2', 9);   // [2026-12-21] 종목명 / 코드 in one column
  const fillCols = useColWidths('autoboth.cols.methodFillCols', 7);
  const allCols = useColWidths('autoboth.cols.methodAllCols2', 10); // [2026-12-21] + VRM 매매 column
  const [filter, setFilter] = useState<MethodRowFilter>('all');
  const [allFilter, setAllFilter] = useState<AllFilter>('all');

  // [2026-11-30] "제세금 포함" (shared with 보유 현황 / 매매 결과): every realized figure below comes from these trades
  const net = useStore((s) => s.feesIncluded);
  const setNet = useStore((s) => s.setFeesIncluded);
  const trades = useMemo(() => netTrades(snap?.trades || [], net), [snap, net]);
  const connected = status.conn === 'connected';
  const day = snap?.date || status.date;
  const replayX = snap?.replay?.cursor ?? null;
  // a past day or a replay: everything is read-only (the switches and the target lists are today's settings)
  const liveNow = !!status.live && replayX === null;
  const tick = status.live && snap ? Math.floor(snap.generatedAt / REFRESH_MS) : 0;
  const hostKey = `${status.mode}/${status.conn}`;

  // [2026-11-29] status only: the on / off switches are on the control tab. The target lists below are still stored from here
  const swBusy = false;

  const modes = useMemo(() => strategyModes(control), [control]);
  // [2026-12-13] (user A plan, Codex 13th re-review) the same reading as the summary (a status without running = the running bot's)
  const botRunning = botRunningOf(control);
  // what the bot itself said about its real-order strategies today (start line / block line), newest per strategy
  // [2026-12-13, Codex review 5] only this run's lines (an earlier run of the day said what IT started with)
  const runStart = runStartMs(control.status);
  const liveNote = useMemo(() => liveNotes(snap?.strategyNotes, snap?.lastLineTs || 0, runStart), [snap, runStart]);
  const units = useMemo(() => unitInfos(control, botRunning, liveNow ? { dryRun: !!control.status?.dry_run, liveNote } : {}), [control, botRunning, liveNow, liveNote]);
  const edge = useSideData('edge', day, replayX, tick, hostKey);
  const vwap = useSideData('vwap', day, replayX, tick, hostKey);
  const vrmD = useSideData('vrm', day, replayX, tick, hostKey);
  const sideData: Record<Exclude<SideStrategy, 'vrm'>, SideData> = { edge, vwap };
  // [2026-12-21] the VRM card: the control tab's VRM banner state; (user) its 현황 shows here too (was a link to the control tab)
  const vrmB = useVrmBoard(control.vrm, botRunning);
  const vrmRun = botRunning === true && vrmB && (vrmB.run === 'paper' || vrmB.run === 'live') ? vrmB.run : null;
  // [2026-12-25] the VRM view = methodTab 'vrm' (another page or a tile picking a method leaves it)
  const vrmTg = targetsInUse(control.targets?.vrm, botRunning);
  const buildVrm = (mode?: 'paper' | 'live') =>
      methodRows('vrm', {
        symbols: snap?.symbols || [],
        trades,
        evalLast: vrmD.evals?.last,
        evalCount: vrmD.evals?.count,
        paperStatus: vrmD.pst?.symbols,
        paperTrades: vrmD.paperTrades,
        targets: liveNow && vrmTg.from !== 'unknown' && vrmTg.from !== 'none' ? vrmTg.list : undefined,
        emptyIsNone: true,
        mode,
      });
  const vrmRows = useMemo(
    () => buildVrm(liveNow ? (vrmRun ?? undefined) : undefined),
    [snap, trades, vrmD.evals, vrmD.pst, vrmD.paperTrades, liveNow, control.targets, botRunning, vrmRun], // eslint-disable-line react-hooks/exhaustive-deps
  );

  // [2026-12-21] (user) one builder for the method's rows: all records (rowsBy - 종합 현황, totals, recent records) or, for a side
  // method's 가상 / 실전 tile, only that path's records (unitRows)
  const buildRows = (m: TradeStrategy, mode?: 'live' | 'paper'): MethodRow[] => {
    const d = m === 'rule' ? null : sideData[m];
    return methodRows(m, {
      symbols: snap?.symbols || [],
      trades,
      condTitle: (k) => condTitle(conditions, 'buy', k),
      reasonKo: (r) => reasonKo(r) || '',
      evalLast: d?.evals?.last,
      evalCount: d?.evals?.count,
      paperStatus: d?.pst?.symbols,
      paperTrades: d?.paperTrades,
      paperStateOff: liveNow && modes[m].live === true,
      targets: liveNow ? targetsInUse(control.targets?.[m], botRunning).list : undefined,
      mode,
    });
  };
  const rowsBy = useMemo(() => {
    const out = {} as Record<TradeStrategy, MethodRow[]>;
    for (const m of TRADE_STRATEGIES) out[m] = buildRows(m);
    return out;
  }, [snap, conditions, edge.evals, edge.pst, edge.paperTrades, vwap.evals, vwap.pst, vwap.paperTrades, liveNow, modes, control.targets, botRunning]); // eslint-disable-line react-hooks/exhaustive-deps
  const totalsBy = useMemo(() => ({ rule: methodTotals(rowsBy.rule), edge: methodTotals(rowsBy.edge), vwap: methodTotals(rowsBy.vwap) }), [rowsBy]);
  const lastTsBy = useMemo(() => {
    const out = {} as Record<TradeStrategy, number>;
    for (const m of TRADE_STRATEGIES) out[m] = rowsBy[m].reduce((a, r) => Math.max(a, r.stateTs || 0), 0);
    return out;
  }, [rowsBy]);

  const inSnap = (code: string) => !!snap?.symbols.some((s) => s.code === code);
  // [2026-11-29] AutoBotHtsH: a click selects and the other windows follow in the background - this window stays in front
  const go: Go = (code, m) => {
    if (staysHere()) {
      if (inSnap(code)) setTimelineMethod(m);
      return syncCode(code);
    }
    if (!inSnap(code)) return showCode(code);
    setTimelineMethod(m);
    select(code);
    setTab('timeline');
  };

  // [2026-11-29] the tile picked: 종합 현황 or one of the six units (the store keeps the method - other pages open it by method)
  const [unitPick, setUnitPick] = useState<UnitKey | null>(null);
  const ruleUnit = activeRuleUnit(control, botRunning);
  // [2026-12-31] (user "각 매매 방식별로 보이도록") every tile can be picked, also with the bot off or on a past day (was: only what runs)
  const unitOfTab = (m: TradeStrategy): UnitKey =>
    viewUnitOf(m, units, { picked: unitPick, liveNow, ruleUnit, records: { live: totalsBy[m].buys + totalsBy[m].sells, paper: totalsBy[m].paperBuys } });
  const [vrmPick, setVrmPick] = useState<'paper' | 'live' | null>(null);
  const vrmStored = vrmB && (vrmB.run === 'paper' || vrmB.run === 'live') ? vrmB.run : null;
  const vrmDay = vrmRows.some((r) => r.orders || r.buys || r.sells) ? 'live' : vrmRows.some((r) => r.paperBuys) ? 'paper' : null;
  const vrmShow: 'paper' | 'live' = vrmPick ?? (liveNow ? vrmRun : null) ?? vrmDay ?? vrmRun ?? vrmStored ?? 'paper';
  const sel: UnitKey | 'all' | 'vrm' = tab === 'vrm' ? 'vrm' : tab === 'all' ? 'all' : unitOfTab(tab);
  const method: TradeStrategy | null = sel === 'all' || sel === 'vrm' ? null : UNIT_METHOD[sel];
  const pickUnit = (k: UnitKey) => {
    setUnitPick(k);
    setTabM(UNIT_METHOD[k]);
  };
  const pickVrm = (md: 'paper' | 'live') => {
    setVrmPick(md);
    setTabM('vrm');
  };
  const pickAll = () => setTabM('all');
  /** the day's records of a unit: the rule records belong to the rule unit in use (the other one has none of its own) */
  const ownsData = (k: UnitKey) => !UNIT_VARIANT[k] || k === ruleUnit;
  /** the VRM page: only the picked path's records */
  const vrmUnitRows = useMemo(() => (sel === 'vrm' ? buildVrm(vrmShow) : vrmRows), [sel, vrmShow, vrmRows]); // eslint-disable-line react-hooks/exhaustive-deps
  // [2026-12-21] (user: "감시 · 기록 종목" follows the tile picked) the rows of the picked unit: a side method's 가상 / 실전 tile shows
  // only that path's records, a rule tile without records of its own (ownsData) shows the target list without records
  const unitRows = useMemo(() => {
    if (sel === 'all' || sel === 'vrm') return null;
    const m = UNIT_METHOD[sel];
    if (m !== 'rule') return buildRows(m, UNIT_MODE[sel]);
    return ownsData(sel) ? rowsBy.rule : rowsBy.rule.filter((r) => !r.extra).map((r) => ({ ...unitBlank(r) }));
  }, [sel, rowsBy, snap, conditions, edge.evals, edge.pst, edge.paperTrades, vwap.evals, vwap.pst, vwap.paperTrades, liveNow, modes, control.targets, botRunning, ruleUnit]); // eslint-disable-line react-hooks/exhaustive-deps
  const unitTotals = useMemo(() => (unitRows ? methodTotals(unitRows) : null), [unitRows]);
  const watchedN = useMemo(() => {
    const set = new Set<string>();
    for (const m of TRADE_STRATEGIES) for (const r of rowsBy[m]) if (r.watched) set.add(r.code);
    return set.size;
  }, [rowsBy]);

  // recent records: the last thing the bot wrote per symbol and method + the real fills
  const logItems = useMemo(() => {
    const items: { ts: number; method: TradeStrategy | 'vrm'; mode?: 'live' | 'paper'; code: string; name: string; text: string }[] = [];
    if (sel === 'vrm') {
      for (const r of vrmUnitRows) if (r.stateTs && r.stateSrc) items.push({ ts: r.stateTs, method: 'vrm', mode: r.stateMode, code: r.code, name: r.name, text: r.state });
      return items.sort((a, b) => b.ts - a.ts).slice(0, 6);
    }
    for (const m of TRADE_STRATEGIES) {
      if (method && m !== method) continue;
      for (const r of rowsBy[m]) if (r.stateTs && r.stateSrc) items.push({ ts: r.stateTs, method: m, mode: r.stateMode ?? (m === 'rule' ? 'live' : undefined), code: r.code, name: r.name, text: r.state });
    }
    for (const t of trades) {
      const m = strategyOfTrade(t);
      if (method && m !== method) continue;
      items.push({ ts: t.ts, method: m, mode: 'live', code: t.code, name: t.name, text: `${t.side === 'BUY' ? '매수' : '매도'} 체결 ${fmtInt(t.qty)}주 @ ${t.approx ? '≈' : ''}${fmtInt(t.price)}${t.side === 'SELL' && Number.isFinite(t.pnlKrw) ? ` · ${fmtKrw(t.pnlKrw)}` : ''}` });
    }
    return items.sort((a, b) => b.ts - a.ts).slice(0, 6);
  }, [rowsBy, trades, method, sel, vrmUnitRows]);

  const dayKo = liveNow || !day ? '오늘' : `${day.slice(4, 6)}-${day.slice(6, 8)}`;
  return (
    <DayCtx.Provider value={dayKo}>
    <div className="method-view">
      <div className="toolbar method-pick mv-head" title="이 창은 현황만 보여 줍니다. 매매 방식을 켜고 끄는 것은 제어 창의 &quot;매매 방식&quot;에서 합니다 (r003 재시작 후 적용).">
        <b className="mv-title">매매 방식 종합현황</b>
        <span className="mv-clock">
          <svg viewBox="0 0 16 16" aria-hidden="true">
            <circle cx="8" cy="8" r="6.5" />
            <path d="M8 4.5V8l2.5 1.5" />
          </svg>
          {ymd(day)}
          {snap ? ` ${fmtKstTime(snap.generatedAt)}` : ''}
          <span className={`run-dot ${liveNow ? 'on' : ''}`} />
          {replayX !== null ? '리플레이 시점 기준 (조작 잠김)' : status.live ? '실시간' : '지난 날짜 (조작 잠김)'}
        </span>
        <label className="check push-right mv-btn" title={`실현 손익에서 추정 비용을 뺍니다: ${feeLabel()} (보유 현황 / 매매 결과와 같은 설정)`}>
          <input type="checkbox" checked={net} onChange={(e) => setNet(e.target.checked)} /> 제세금 포함
        </label>
        <button type="button" className="mv-btn" title="봇 시작 / 정지 / 재시작, 한도 · 청산 기준" onClick={() => setTab('control')}>
          제어
        </button>
        <button type="button" className="mv-btn" title="실제 매매 결과 (기간 합계 · CSV)" onClick={() => openResults(method ?? 'all', 'live')}>
          매매 결과
        </button>
        <button type="button" className="mv-btn" title="가상 매매 장부" onClick={() => setTab('paper')}>
          가상 매매
        </button>
      </div>
      <MethodCards
        units={units}
        sel={sel}
        ruleUnit={ruleUnit}
        unitOfTab={unitOfTab}
        pickUnit={pickUnit}
        pickAll={pickAll}
        vrm={vrmB}
        vrmRun={vrmRun}
        pickVrm={pickVrm}
        vrmShow={vrmShow}
      />
      {sel === 'vrm' ? (
        <VrmBanner vrm={vrmB} run={vrmShow} running={vrmRun === vrmShow} rows={vrmUnitRows} tg={vrmTg} evals={vrmD.evals?.total} onClose={pickAll} />
      ) : (
      <CommonPanel
        sel={sel}
        units={units}
        totalsBy={totalsBy}
        net={net}
        rowsBy={rowsBy}
        lastTsBy={lastTsBy}
        watched={watchedN}
        ownsData={ownsData}
        ruleUnit={ruleUnit}
        targetsOf={(m) => targetsInUse(control.targets?.[m], botRunning)}
        evalsOf={(m) => (m === 'rule' ? undefined : sideData[m].evals?.total)}
        onClose={pickAll}
      />
      )}
      {!liveNow && <p className="muted small method-line">지난 날짜 · 리플레이에서는 방식의 상태 · 대상이 지금 설정 기준입니다.</p>}

      {sel === 'vrm' ? (
        <VrmDetail vrm={vrmB} run={vrmShow} rows={vrmUnitRows} side={vrmD} tg={vrmTg} filter={filter} setFilter={setFilter} cols={cols} selected={selected} go={go} inSnap={inSnap} />
      ) : sel === 'all' || !method ? (
        <Overview units={units} rowsBy={rowsBy} vrmRows={vrmRows} totalsBy={totalsBy} allFilter={allFilter} setAllFilter={setAllFilter} cols={allCols} selected={selected} go={go} />
      ) : (
        <MethodDetail
          method={method}
          rows={unitRows ?? rowsBy[method]}
          totals={unitTotals ?? totalsBy[method]}
          unitTag={UNIT_TAG[sel]}
          filter={filter}
          setFilter={setFilter}
          cols={cols}
          fillCols={fillCols}
          liveNow={liveNow}
          connected={connected}
          busy={swBusy}
          botRunning={botRunning}
          hostKey={hostKey}
          lastTs={lastTsBy[method]}
          side={method === 'rule' ? null : sideData[method]}
          go={go}
          inSnap={inSnap}
          onSaved={bumpHistory}
        />
      )}

      <div className="method-log" title="봇이 종목 · 방식별로 마지막에 남긴 기록과 실제 체결 (최근 순)">
        <b>최근 기록</b>
        {logItems.length ? (
          logItems.map((l, i) => (
            <span key={`${l.ts}-${l.code}-${i}`} className="log-item" onClick={() => go(l.code, l.method === 'vrm' ? 'auto' : l.method)}>
              <i className="mono">{fmtKstTime(l.ts)}</i>
              <em className={`m-${l.method}`}>
                [{l.method === 'vrm' ? 'VRM' : TRADE_STRATEGY_SHORT[l.method]}
                {l.mode ? `-${l.mode === 'live' ? '실전' : '가상'}` : ''}]
              </em>
              {l.name || l.code} {l.text}
            </span>
          ))
        ) : (
          <span className="muted">기록 없음</span>
        )}
      </div>
    </div>
    </DayCtx.Provider>
  );
}

// ---- common panel: 모드 / 상태 / 대상 / 오늘 / 기록 of the tile picked ------------------------------------------------------------------

function CommonPanel(props: {
  sel: UnitKey | 'all';
  units: UnitInfo[];
  totalsBy: Record<TradeStrategy, MethodTotals>;
  rowsBy: Record<TradeStrategy, MethodRow[]>;
  lastTsBy: Record<TradeStrategy, number>;
  watched: number;
  ownsData: (k: UnitKey) => boolean;
  ruleUnit: UnitKey;
  targetsOf: (m: TradeStrategy) => { list: string[]; from: 'running' | 'stored' | 'none' | 'unknown' };
  /** [2026-11-30] the realized figures are net of the estimated costs */
  net?: boolean;
  /** [2026-12-21] the day's judged bars of a side method (undefined = not read / rule) */
  evalsOf: (m: TradeStrategy) => number | undefined;
  /** [2026-12-21] × of a unit's banner: back to 종합 현황 */
  onClose: () => void;
}) {
  const dayKo = useContext(DayCtx);
  const { sel, totalsBy: tb, rowsBy } = props;
  const item = (k: string, v: ReactNode, title?: string, cls = '') => (
    <div className={`mv-stat ${cls}`} title={title}>
      <span>{k}</span>
      <b>{v}</b>
    </div>
  );
  if (sel === 'all') {
    const real = TRADE_STRATEGIES.reduce((a, s) => ({ buys: a.buys + tb[s].buys, sells: a.sells + tb[s].sells, pnl: a.pnl + tb[s].realizedKrw, hold: a.hold + tb[s].holding }), { buys: 0, sells: 0, pnl: 0, hold: 0 });
    const paper = (['edge', 'vwap'] as const).reduce((a, s) => ({ buys: a.buys + tb[s].paperBuys, sells: a.sells + tb[s].paperSells, hold: a.hold + tb[s].paperHolding, net: a.net + rowsBy[s].reduce((x, r) => x + r.paperNetPct, 0) }), { buys: 0, sells: 0, hold: 0, net: 0 });
    const lastTs = Math.max(0, ...TRADE_STRATEGIES.map((s) => props.lastTsBy[s]));
    const nRun = runningUnitsKo(props.units);
    return (
      <div className="mv-banner all">
        <div className="mv-banner-head">
          <b>종합 현황</b>
          <i className="tl-mode var">{dayKo}</i>
        </div>
        <div className="mv-stats">
          {item('모드', '모든 방식 합계', '실제 매매와 가상 매매는 더하지 않고 따로 보여 줍니다')}
          {item('상태', `실행 중 ${nRun}`, '실행 중인 봇이 신규 진입을 확인해 준 방식 수')}
          {item('대상', `감시 ${props.watched}종목`, 'r003 이 감시하는 종목 (방식이 겹쳐도 한 번만 셉니다)')}
          {item(`${dayKo} 실전`, <>매수 {real.buys} · 매도 {real.sells} · 보유 {real.hold}</>, '실제 체결 (봇 거래 로그 기준, 규칙 · Edge AI · VWAP 합)')}
          {item(`실현 손익 (실전${props.net ? ', 제세금 포함' : ''})`, <span className={pnlClass(real.sells ? real.pnl : undefined)}>{real.sells ? fmtKrw(real.pnl) : '-'}</span>, `실제 매매의 실현 손익 합 (가상 매매와 더하지 않습니다)${props.net ? ` - ${feeLabel()} 차감` : ''}`)}
          {item(
            `${dayKo} 가상`,
            <>
              매수 {paper.buys} · 청산 {paper.sells} · 보유 {paper.hold}
              {paper.sells ? <i className={pnlClass(paper.net)}> 순수익률 합 {sp(paper.net)}</i> : null}
            </>,
            '가상 매매: 매수 / 청산 건수와 청산 건의 순수익률 합 (금액이 아니며 실전 손익과 더하지 않습니다)',
            'paper',
          )}
          {item('마지막 갱신', <span className="mono">{lastTs ? fmtKstTime(lastTs) : '-'}</span>, '봇이 마지막으로 남긴 기록 시각')}
        </div>
      </div>
    );
  }
  const u = props.units.find((x) => x.key === sel)!;
  const t = tb[u.method];
  const owns = props.ownsData(u.key);
  const tg = props.targetsOf(u.method);
  const tgTitle = tg.from === 'running' ? '실행 중인 봇의 대상 종목 설정' : tg.from === 'stored' ? '저장된 대상 종목 설정 (봇 꺼짐)' : tg.from === 'unknown' ? '실행 중인 봇의 대상 종목 설정을 확인할 수 없습니다 (감시 종목 수만 표시)' : '대상 종목 설정을 읽지 못했습니다';
  const evals = props.evalsOf(u.method);
  return (
    <div className={`mv-banner m-${u.method} ${u.mode}`}>
      <div className="mv-banner-head">
        <b>{UNIT_KO[u.key]}</b>
        <i className={`tl-mode ${UNIT_VARIANT[u.key] ? 'var' : u.mode === 'live' ? 'live' : 'paper'}`}>{UNIT_TAG[u.key]}</i>
        <button type="button" className="mv-x" title="종합 현황으로" onClick={props.onClose}>
          ×
        </button>
      </div>
      <div className="mv-stats">
        {item(
          '선택 방식',
          <>
            {UNIT_KO[u.key]} <i className={`tl-mode ${u.mode === 'live' ? 'live' : 'paper'}`}>{UNIT_VARIANT[u.key] ? `${u.mode === 'live' ? '실전' : '가상'} · ${UNIT_TAG[u.key].split(' ')[0]}` : u.mode === 'live' ? '실전 매매' : '가상 매매'}</i>
          </>,
        )}
        {item(
          '봇 상태',
          <span className={`ust-${u.state}`}>
            {u.stateKo}
            {u.locked ? <i className="muted"> · {u.locked}</i> : null}
          </span>,
          '실행 중인 봇이 알려 준 값 기준 (봇이 꺼져 있거나 알려 주지 않으면 실행 중으로 표시하지 않습니다)',
        )}
        {item('대상', `${t.targets}종목${tg.list.length ? ` (지정 ${tg.list.length})` : ''}`, tgTitle)}
        {!owns
          ? item(dayKo, <span className="muted">{UNIT_SHORT[props.ruleUnit]} 쪽에 기록</span>, '규칙 매매는 Normal / Extended 중 하나만 돌고, 로그는 둘을 구분하지 않습니다. 그날의 규칙 매매 기록은 쓰이는 쪽 칸에 모읍니다.')
          : u.mode === 'live'
            ? item(
                dayKo,
                <>
                  매수 {t.buys} · 매도 {t.sells} · 보유 {t.holding}
                  {t.sells ? <i className={pnlClass(t.realizedKrw)}> {fmtKrw(t.realizedKrw)}</i> : null}
                </>,
                '실제 체결 (봇 거래 로그 기준)',
              )
            : item(dayKo, <>가상 매수 {t.paperBuys} · 청산 {t.paperSells} · 보유 {t.paperHolding}</>, '가상 매매 장부 기준 (실제 주문 없음)')}
        {item('마지막 갱신', <span className="mono">{owns && props.lastTsBy[u.method] ? fmtKstTime(props.lastTsBy[u.method]) : '-'}</span>, '봇이 이 방식에 대해 마지막으로 남긴 기록 시각')}
        {u.method !== 'rule' && item('봉별 판정', evals !== undefined ? `${fmtInt(evals)}행` : '-', '오늘 이 방식이 1분봉마다 남긴 판정 기록 수 (가상 · 실전 합)')}
      </div>
    </div>
  );
}

// ---- [2026-12-21] (user picture) the method cards: 종합 현황 + 규칙 / Edge AI / VWAP with their 가상 / 실전 tiles + VRM ------------

const MODE_KO = { paper: '가상 매매', live: '실전 매매' } as const;

function MethodCards(props: {
  units: UnitInfo[];
  sel: UnitKey | 'all' | 'vrm';
  ruleUnit: UnitKey;
  unitOfTab: (m: TradeStrategy) => UnitKey;
  pickUnit: (k: UnitKey) => void;
  pickAll: () => void;
  vrm: VrmBoard | null;
  /** VRM runs now (the running bot, paper / live) - null: not selectable */
  vrmRun: 'paper' | 'live' | null;
  pickVrm: (md: 'paper' | 'live') => void;
  /** the VRM path the page shows / opens with */
  vrmShow: 'paper' | 'live';
}) {
  const { units, vrm, vrmRun } = props;
  const sel = props.sel === 'vrm' ? 'all' : props.sel; // the unit tiles' selection
  // the rule card shows one variant's 가상 / 실전 pair: the one last shown, else the picked tile's, else the one in use
  const [ruleView, setRuleView] = useState<RuleVariant | null>(null);
  const ruleV: RuleVariant = ruleView || (sel !== 'all' && UNIT_VARIANT[sel]) || UNIT_VARIANT[props.ruleUnit] || 'normal';
  const byKey = (k: UnitKey) => units.find((u) => u.key === k);
  const pairOf = (m: TradeStrategy): UnitKey[] => (m === 'rule' ? [RULE_PAPER_UNIT[ruleV], RULE_UNIT[ruleV]] : m === 'edge' ? ['edge_paper', 'edge_live'] : ['vwap_paper', 'vwap_live']);
  const paperN = units.filter((u) => u.mode === 'paper' && u.entryRunning === true).length + (vrmRun === 'paper' ? 1 : 0);
  const liveN = units.filter((u) => u.mode === 'live' && u.entryRunning === true).length + (vrmRun === 'live' ? 1 : 0);
  const methodsN = TRADE_STRATEGIES.length + (vrm ? 1 : 0);
  const methodsRun = TRADE_STRATEGIES.filter((m) => units.some((u) => u.method === m && u.entryRunning === true)).length + (vrmRun ? 1 : 0);
  const pct = methodsN ? Math.round((methodsRun / methodsN) * 100) : 0;
  const nowOf = (us: UnitInfo[]): string => {
    const u = us.find((x) => x.entryRunning === true) || us.find((x) => x.switchOn === true);
    return u ? `${MODE_KO[u.mode]} ${u.stateKo}` : '매매 중지';
  };
  // VRM: what the control tab's VRM banner says (r003 decides at its start; a stopped bot promises nothing)
  const vrmKo = (mode: 'paper' | 'live'): string => {
    if (!vrm) return '확인 불가';
    if (vrm.run === 'loading') return '확인 중';
    if (vrm.run === 'unknown') return '확인 안 됨';
    if (mode === 'live' && vrm.run === 'live_refused') return '실전 · 매수 없음';
    if (vrm.run !== mode) return '중지';
    return vrmRun ? '실행 중' : '켜짐 · 봇 꺼짐';
  };
  return (
    <div className="mv-cards">
      <div className={`mv-card all ${props.sel === 'all' ? 'sel' : ''}`} onClick={props.pickAll} title="모든 매매 방식의 합계와 종목별 현황">
        <div className="mv-sum">
          <div>
            <b className="mv-card-title">종합 현황</b>
            <p className="mv-big">
              실행 중 <b>{methodsRun}</b> <span className="muted">/ {methodsN}개 방식</span>
            </p>
            <p className="muted small">
              가상 매매: {paperN}개 · 실전 매매: {liveN}개
            </p>
          </div>
          <div className="mv-ring" title={`실행 중인 봇이 신규 진입을 확인해 준 방식 ${methodsRun} / ${methodsN} (${runningUnitsKo(units)})`}>
            <svg viewBox="0 0 36 36">
              <circle className="bg" cx="18" cy="18" r="15.9" />
              <circle className="fg" cx="18" cy="18" r="15.9" strokeDasharray={`${pct} ${100 - pct}`} />
            </svg>
            <span>
              <b>{pct}%</b>
              <i>
                {methodsRun}/{methodsN}
              </i>
            </span>
          </div>
        </div>
        <div className="mv-chips">
          <span className="mv-chip paper">가상 실행: {paperN}</span>
          <span className="mv-chip live">실전 실행: {liveN}</span>
        </div>
      </div>
      {TRADE_STRATEGIES.map((m) => {
        const us = pairOf(m)
          .map(byKey)
          .filter((u): u is UnitInfo => !!u);
        const selM = sel !== 'all' && UNIT_METHOD[sel] === m;
        const runK = props.unitOfTab(m);
        return (
          <div key={m} className={`mv-card m-${m} ${selM ? 'sel' : ''} ${us.some((u) => u.entryRunning === true) ? '' : 'idle'}`}>
            <div
              className="mv-card-head"
              onClick={() => (setRuleView(null), props.pickUnit(runK))}
              title="누르면 아래 현황과 상세가 이 방식으로 바뀝니다 (매매를 켜거나 끄지 않습니다)"
            >
              <b className="mv-card-title">
                {TRADE_STRATEGY_KO[m]}
                {m === 'rule' ? ' (Rule)' : ''}
              </b>
              {m === 'rule' && (
                <span className="mv-var">
                  {(['normal', 'extended'] as const).map((v) => (
                    <button
                      key={v}
                      type="button"
                      className={ruleV === v ? 'on' : ''}
                      title={`${v === 'normal' ? 'Normal' : 'Extended'} 조건값의 가상 / 실전 타일${RULE_UNIT[v] === props.ruleUnit ? ' (지금 쓰는 조건값)' : ' (지금 쓰지 않는 조건값 - 기록 없음)'}`}
                      onClick={(e) => {
                        e.stopPropagation();
                        setRuleView(v); // shows that variant's tiles
                      }}
                    >
                      {v === 'normal' ? 'Normal' : 'Extended'}
                      {RULE_UNIT[v] === props.ruleUnit ? <i className="mv-dot" /> : null}
                    </button>
                  ))}
                </span>
              )}
            </div>
            <div className="mv-subs">
              {us.map((u) => {
                const on = u.entryRunning === true;
                return (
                  <button
                    key={u.key}
                    type="button"
                    className={`mv-sub ${u.mode} ${sel === u.key ? 'sel' : ''} ${on ? 'on' : 'off'}`}
                    onClick={() => props.pickUnit(u.key)}
                    title={`${UNIT_SHORT[u.key]}: ${u.stateKo}${u.locked ? ` · ${u.locked}` : ''}${on ? '' : '\n지금 실행 중은 아닙니다 - 그날의 기록을 봅니다'}`}
                  >
                    <span>{MODE_KO[u.mode]}</span>
                    <b className={`ust-${u.state}`}>{u.stateKo}</b>
                  </button>
                );
              })}
            </div>
            <p className="mv-now">
              현재: <span className={us.some((u) => u.entryRunning === true) ? 'ust-run' : 'muted'}>{nowOf(us)}</span>
              {selM ? <i className="muted"> (선택됨)</i> : null}
            </p>
          </div>
        );
      })}
      {vrm !== undefined && (
        <div className={`mv-card m-vrm ${props.sel === 'vrm' ? 'sel' : ''} ${vrmRun ? '' : 'idle'}`} title={vrm ? `${vrm.eyebrow}\n${vrm.headline}\n${vrm.sub}\n\n켜고 끄기: 제어 창 VRM 카드` : 'VRM 설정을 읽지 못했습니다 (서버가 VRM 설정을 모름)'}>
          <div className="mv-card-head" onClick={() => props.pickVrm(props.vrmShow)} title="누르면 아래 현황과 상세가 VRM 매매로 바뀝니다 (매매를 켜거나 끄지 않습니다)">
            <b className="mv-card-title">VRM 매매</b>
          </div>
          <div className="mv-subs">
            {(['paper', 'live'] as const).map((md) => (
              <button
                key={md}
                type="button"
                className={`mv-sub ${md} ${props.sel === 'vrm' && props.vrmShow === md ? 'sel' : ''} ${vrmRun === md ? 'on' : 'off'}`}
                onClick={() => props.pickVrm(md)}
                title={`VRM ${MODE_KO[md]} 현황${vrmRun === md ? '' : '\n지금 실행 중은 아닙니다 - 그날의 기록을 봅니다'}`}
              >
                <span>{MODE_KO[md]}</span>
                <b className={vrmRun === md ? 'ust-run' : vrm?.run === 'live_refused' && md === 'live' ? 'ust-pending' : ''}>{vrmKo(md)}</b>
              </button>
            ))}
          </div>
          <p className="mv-now">
            현재: <span className={vrmRun ? 'ust-run' : 'muted'}>{vrmRun ? `${MODE_KO[vrmRun]} 실행 중` : vrm && (vrm.run === 'paper' || vrm.run === 'live') ? `${MODE_KO[vrm.run]} (봇 꺼짐)` : '매매 중지'}</span>
          </p>
        </div>
      )}
    </div>
  );
}

// ---- overview -----------------------------------------------------------------------------------------------------------------

function cellOf(r: MethodRow | undefined): { text: string; cls: string; title: string } {
  if (!r) return { text: '-', cls: 'muted', title: '이 방식의 대상 · 기록이 아닙니다' };
  const title = r.stateRaw ? `${r.state}\n${r.stateRaw}` : r.state;
  if (r.holdQty) return { text: `보유 ${r.holdQty}주${r.holdPnlPct !== undefined ? ` ${sp(r.holdPnlPct)}` : ''}`, cls: 'held', title };
  if (r.paperEntry !== undefined) return { text: `가상 보유 @ ${fmtInt(r.paperEntry)}`, cls: 'pheld', title };
  if (r.notTarget) return { text: '대상 아님', cls: 'muted', title: '이 방식의 대상 종목 지정에 없는 종목입니다 (신규 매수 안 함)' };
  if (!r.stateSrc) return { text: '기록 없음', cls: 'muted', title };
  return { text: `${r.stateMode === 'paper' ? '[가상] ' : ''}${r.state}`, cls: `res-${r.stateKind === 'none' || r.stateKind === 'info' ? '' : r.stateKind}`, title };
}

function Overview(props: {
  units: UnitInfo[];
  rowsBy: Record<TradeStrategy, MethodRow[]>;
  /** [2026-12-21] (user) the VRM column: its last record per symbol */
  vrmRows: MethodRow[];
  totalsBy: Record<TradeStrategy, MethodTotals>;
  allFilter: AllFilter;
  setAllFilter: (f: AllFilter) => void;
  cols: ColWidths;
  selected: string | null;
  go: Go;
}) {
  const { rowsBy, totalsBy: tb, cols } = props;
  const dayKo = useContext(DayCtx);
  const by = useMemo(() => {
    const m = {} as Record<TradeStrategy | 'vrm', Map<string, MethodRow>>;
    for (const s of TRADE_STRATEGIES) m[s] = new Map(rowsBy[s].map((r) => [r.code, r]));
    m.vrm = new Map(props.vrmRows.map((r) => [r.code, r]));
    return m;
  }, [rowsBy, props.vrmRows]);
  // [2026-12-21] (user: 종합 현황 = 네 방식의 대상 전체) a symbol is listed when it is a target of one of the four methods (or one
  // of them holds it) - a symbol only in the log (기록) or outside every target list is not
  const all = useMemo(() => {
    const codes = new Map<string, { code: string; name: string; nxt?: boolean; watched: boolean; collector: boolean }>();
    for (const s of OV_METHODS)
      for (const r of onlyTargets(s === 'vrm' ? props.vrmRows : rowsBy[s])) {
        const e = codes.get(r.code) || { code: r.code, name: r.name, nxt: r.nxt, watched: false, collector: false };
        e.watched = e.watched || r.watched;
        e.collector = e.collector || r.collector;
        if (!e.name) e.name = r.name;
        codes.set(r.code, e);
      }
    const rank = (c: string) => {
      const rs = TRADE_STRATEGIES.map((s) => by[s].get(c));
      if (rs.some((r) => r?.holdQty)) return 0;
      if (rs.some((r) => r && r.buys + r.sells > 0)) return 1;
      if (rs.some((r) => r && (r.paperEntry !== undefined || r.signals + r.orders + r.paperBuys > 0))) return 2;
      return 3;
    };
    return [...codes.values()].sort((a, b) => rank(a.code) - rank(b.code) || a.code.localeCompare(b.code));
  }, [rowsBy, by, props.vrmRows]);
  const pick = (f: AllFilter) =>
    all.filter((c) => {
      const rs = TRADE_STRATEGIES.map((s) => by[s].get(c.code));
      if (f === 'watch') return c.watched;
      if (f === 'traded') return rs.some((r) => r && r.buys + r.sells > 0); // VRM real fills are VWAP live fills (counted there)
      if (f === 'holding') return rs.some((r) => r?.holdQty);
      return true;
    });
  const shown = pick(props.allFilter);
  const watched = all.filter((c) => c.watched).length;
  const real = TRADE_STRATEGIES.reduce((a, s) => ({ buys: a.buys + tb[s].buys, sells: a.sells + tb[s].sells, pnl: a.pnl + tb[s].realizedKrw, hold: a.hold + tb[s].holding }), { buys: 0, sells: 0, pnl: 0, hold: 0 });
  const paper = (['edge', 'vwap'] as const).reduce((a, s) => ({ buys: a.buys + tb[s].paperBuys, sells: a.sells + tb[s].paperSells, hold: a.hold + tb[s].paperHolding, net: a.net + rowsBy[s].reduce((x, r) => x + r.paperNetPct, 0) }), { buys: 0, sells: 0, hold: 0, net: 0 });
  const nRun = runningUnitsKo(props.units);
  const th = (i: number, label: string, cls = '', title?: string) => (
    <th className={cls} title={title}>
      {label}
      <ColGrip cols={cols} i={i} />
    </th>
  );
  return (
    <>
      <div className="method-sum">
        <div className="ms-box run">
          <b title="실행 중인 봇이 신규 진입을 확인해 준 실행 단위 수">
            실행 중인 매매 방식 {nRun}
          </b>
          {props.units.map((u) => (
            <span key={u.key} className={`run-chip ust-${u.state}`} title={u.stateKo}>
              {UNIT_SHORT[u.key]} {u.entryRunning === true ? '✓' : u.state === 'unknown' ? '?' : '×'}
            </span>
          ))}
        </div>
      </div>

      <div className="toolbar method-bar">
        <h4 title="규칙 · Edge AI · VWAP · VRM 중 한 방식이라도 대상으로 삼거나 보유한 종목">종목별 현황 · 네 방식의 대상 종목 (방식별 마지막 기록)</h4>
        <div className="seg">
          {(Object.keys(ALL_FILTER_KO) as AllFilter[]).map((f) => (
            <button key={f} type="button" className={props.allFilter === f ? 'on' : ''} onClick={() => props.setAllFilter(f)}>
              {ALL_FILTER_KO[f]} {pick(f).length}
            </button>
          ))}
        </div>
        <span className="muted small">칸 = 그 방식에 대해 봇이 마지막으로 남긴 기록 (앱이 판정하지 않습니다). 칸을 누르면 그 방식의 타임라인</span>
      </div>
      <div className="table-wrap">
        <ColReset cols={cols} />
        <table {...colTable(cols, 'grid compact method-grid method-all')}>
          <ColGroup cols={cols} />
          <thead>
            <ColTr cols={cols} head>
              {th(0, '코드')}
              {th(1, '종목명')}
              {th(2, '현재가 (전일 대비)', 'num')}
              {th(3, '구분')}
              {th(4, '규칙 매매', 'm-rule')}
              {th(5, 'Edge AI 매매', 'm-edge')}
              {th(6, 'VWAP 매매', 'm-vwap')}
              {th(7, 'VRM 매매', 'm-vrm', 'VWAP 회복 모멘텀: 봇이 마지막으로 남긴 기록 (VRM 실전 체결은 VWAP 실전 장부에 함께 기록됩니다)')}
              {th(8, `${dayKo} 매매 (실전)`, 'num', '실제 체결: 방식 매수 / 매도')}
              {th(9, '실현 · 가상', 'num', '실제 실현 손익 · 가상 매매 순수익률 합 (따로 표시)')}
            </ColTr>
          </thead>
          <tbody>
            {shown.map((c) => {
              const rs = TRADE_STRATEGIES.map((s) => by[s].get(c.code));
              const traded = TRADE_STRATEGIES.map((s, i) => {
                const r = rs[i];
                return r && r.buys + r.sells > 0 ? `${TRADE_STRATEGY_SHORT[s]} ${r.buys}/${r.sells}` : '';
              }).filter(Boolean);
              const pnl = rs.reduce((a, r) => a + (r && r.sells ? r.realizedKrw : 0), 0);
              const sold = rs.some((r) => r && r.sells > 0);
              const pNet = rs.reduce((a, r) => a + (r && r.paperSells ? r.paperNetPct : 0), 0);
              const pSold = rs.some((r) => r && r.paperSells > 0);
              return (
                <ColTr cols={cols} key={c.code} className={`${c.code === props.selected ? 'sel' : ''}${rs.some((r) => r?.holdQty) ? ' row-held' : ''}`} onClick={() => props.go(c.code, 'auto')} onDoubleClick={() => showCode(c.code)}>
                  <td className="mono">{c.code}</td>
                  <td title={c.name}>
                    {c.name} {c.nxt && <NxtMark />}
                  </td>
                  <td className="num">
                    <PriceTag code={c.code} />
                  </td>
                  <td>
                    {c.watched && <span className="tag">감시</span>}
                    {c.collector && <span className="tag">수집기</span>}
                    {!c.watched && !c.collector && <span className="tag lock">기록</span>}
                  </td>
                  {TRADE_STRATEGIES.map((s, i) => {
                    const cell = cellOf(rs[i]);
                    return (
                      <td
                        key={s}
                        className={`reason mcell ${cell.cls}`}
                        title={cell.title}
                        onClick={(e) => {
                          e.stopPropagation();
                          props.go(c.code, s);
                        }}
                      >
                        {cell.text}
                      </td>
                    );
                  })}
                  {(() => {
                    const cell = cellOf(by.vrm.get(c.code));
                    return (
                      <td className={`reason mcell ${cell.cls}`} title={cell.title}>
                        {cell.text}
                      </td>
                    );
                  })()}
                  <td className="num">{traded.join(' · ')}</td>
                  <td className="num">
                    {sold ? <span className={pnlClass(pnl)}>{fmtKrw(pnl)}</span> : null}
                    {pSold ? <span className={`muted ${pnlClass(pNet)}`}>{`${sold ? ' · ' : ''}가상 ${sp(pNet)}`}</span> : null}
                  </td>
                </ColTr>
              );
            })}
            {!shown.length && (
              <ColTr cols={cols} className="nohover">
                <td colSpan={10} className="muted center">
                  표시할 종목이 없습니다.
                </td>
              </ColTr>
            )}
          </tbody>
        </table>
      </div>
    </>
  );
}

const OV_METHODS = [...TRADE_STRATEGIES, 'vrm'] as const;

/** [2026-12-21] (user) a method's list: its targets (watched / collector, not "대상 아님") and what it holds */
const onlyTargets = (rows: MethodRow[]): MethodRow[] => rows.filter((r) => (!r.notTarget && !r.extra) || !!r.holdQty || r.paperEntry !== undefined);

/** [2026-12-21] (user picture: 매수 판정 프로세스) the steps from the data to the order, and where the picked symbol's newest record
 *  stopped (rows.stageKey - the bot's record, nothing judged here). VWAP: the low-rebound row replaces the trend / VWAP rows */
function ProcessPanel(props: {
  side: SideStrategy | null;
  method: TradeStrategy | 'vrm';
  rows: MethodRow[];
  selected: string | null;
  buyConds: { no: number; order: number; title: string; description?: string; apply?: string; apply_running?: string | null }[];
  condFromRunning: boolean;
}) {
  const { side, method, buyConds, condFromRunning } = props;
  // [2026-12-21] (user picture: 매수 판정 프로세스) the steps from the data to the order, and where the picked symbol's newest record
  // stopped (rows.stageKey - the bot's record, nothing judged here). VWAP: the low-rebound row replaces the trend / VWAP rows
  const selRow = props.rows.find((r) => r.code === props.selected);
  const at = selRow?.stageKey;
  const steps = side
    ? [...STAGE_ROWS[side]]
        .reverse()
        .filter((r) => r.key !== 'held')
        .filter((r) => side !== 'vwap' || (at === 'rebound' ? r.key !== 'trend' && r.key !== 'vwap' : r.key !== 'rebound'))
    : [];
  const atIdx = at ? steps.findIndex((r) => r.key === at) : -1;
  const stepOf = (i: number, key: string): { t: string; c: 'pass' | 'fail' | 'wait' | 'info' | 'none' } => {
    if (!selRow || !at) return { t: '', c: 'none' };
    if (at === 'held') return { t: '통과', c: 'pass' };
    if (atIdx < 0) return { t: '', c: 'none' };
    if (i < atIdx) return { t: '통과', c: 'pass' };
    if (i > atIdx) return { t: '대기', c: 'wait' };
    const res = stageResult(key);
    return res === 'pass' ? { t: key === 'signal' ? '신호' : key === 'order' ? '주문' : '통과', c: 'pass' } : res === 'info' ? { t: '확인', c: 'info' } : { t: '멈춤', c: 'fail' };
  };
  return (
    <section className={`method-side mv-process m-${props.method}`}>
      <h5>
        매수 판정 프로세스 <i>{method === 'rule' ? (condFromRunning ? '실행 중인 봇 기준' : '저장된 설정 기준') : '위에서 아래로 주문까지'}</i>
      </h5>
      <p className="mv-pick" title={selRow?.stateRaw || undefined}>
        {selRow ? (
          <>
            <b>{selRow.name || selRow.code}</b> <span className={`res-${selRow.stateKind === 'none' || selRow.stateKind === 'info' ? '' : selRow.stateKind}`}>{selRow.state}</span>
          </>
        ) : (
          <span className="muted">오른쪽 표에서 종목을 고르면 그 종목의 마지막 기록이 멈춘 단계를 표시합니다</span>
        )}
      </p>
      {method === 'rule' ? (
        buyConds.length ? (
          <ol className="mv-steps rule">
            {buyConds.map((c, i) => {
              const ap = c.apply_running ?? c.apply;
              return (
                <li key={c.no} className={ap === 'off' ? 'st-off' : ap === 'record' ? 'st-rec' : 'st-on'} title={c.description}>
                  <span className="dot">{ap === 'off' ? '' : '✓'}</span>
                  <span className="lbl">
                    {i + 1}. {c.title} <i className="mono muted">{String(c.no).padStart(3, '0')}</i>
                  </span>
                  <em>{ap === 'off' ? '끔' : ap === 'record' ? '기록만' : '적용'}</em>
                </li>
              );
            })}
          </ol>
        ) : (
          <p className="muted small">조건 목록을 읽지 못했습니다.</p>
        )
      ) : (
        <ol className="mv-steps">
          {steps.map((r, i) => {
            const st = stepOf(i, r.key);
            return (
              <li key={r.key} className={`st-${st.c}`}>
                <span className="dot">{st.c === 'pass' ? '✓' : st.c === 'fail' ? '✕' : st.c === 'info' ? '!' : ''}</span>
                <span className="lbl">
                  {i + 1}. {r.label}
                </span>
                <em>{st.t}</em>
              </li>
            );
          })}
        </ol>
      )}
      <p className="muted small">{method === 'rule' ? '규칙 매매는 조건 순서대로 평가합니다. 종목별로 멈춘 조건은 타임라인에서 봅니다.' : '봇이 남긴 마지막 기록 기준입니다 (앱이 판정하지 않습니다). 봉마다의 판정은 타임라인.'} 세부 값은 세부 설정 창.</p>
    </section>
  );
}

function RowsTable(props: {
  rows: MethodRow[];
  anyRows: boolean;
  cols: ColWidths;
  isRule: boolean;
  draft: Set<string> | null;
  toggle: (code: string) => void;
  selected: string | null;
  onRow: (code: string) => void;
  inSnap: (code: string) => boolean;
}) {
  const { cols, draft, toggle, selected } = props;
  const dayKo = useContext(DayCtx);
  const shown = props.rows;
  const th = (i: number, label: string, cls = '', title?: string) => (
    <th className={cls} title={title}>
      {label}
      <ColGrip cols={cols} i={i} />
    </th>
  );
  return (
        <div className="table-wrap">
      <ColReset cols={cols} />
      <table {...colTable(cols, 'grid compact method-grid')}>
        <ColGroup cols={cols} />
        <thead>
          <ColTr cols={cols} head>
            {th(0, '종목명 / 코드')}
            {th(1, '현재가 (전일 대비)', 'num')}
            {th(2, '구분', '', '감시 = r003 이 지금 감시 · 수집기 = 틱 수집기 종목(Edge AI 가상) · 기록 = 감시 대상은 아니지만 보유 / 체결 / 기록 있음 · 대상 아님 = 대상 종목 지정에 없음')}
            {th(3, '현재 상태 (봇의 마지막 기록)', '', '이 방식에 대해 봇이 마지막으로 남긴 기록입니다. 앱이 판정하지 않습니다')}
            {th(4, '시간')}
            {th(5, props.isRule ? '평가 수 · 매수 체결' : '판정 봉 · 신호 · 주문', 'num')}
            {th(6, '보유', 'num', '실제 보유: 수량 @ 원가 · 가상 보유는 "가상"')}
            {th(7, `${dayKo} 매수 / 매도`, 'num')}
            {th(8, '실현 손익', 'num', '실제 매매의 실현 손익 · 가상 매매는 순수익률 합')}
          </ColTr>
        </thead>
        <tbody>
          {shown.map((r) => (
            <ColTr cols={cols}
              key={r.code}
              className={`${r.code === selected ? 'sel' : ''}${r.holdQty || r.paperEntry !== undefined ? ' row-held' : ''}${r.notTarget ? ' not-target' : ''}`}
              onClick={() => (draft ? undefined : props.onRow(r.code))}
              onDoubleClick={() => showCode(r.code)}
              title={draft ? undefined : staysHere() ? '누르면 다른 창(차트 · 현재가 · 타임라인 등)에 이 종목 표시' : props.inSnap(r.code) ? '누르면 타임라인 · 두 번 누르면 다른 창에 종목 표시' : '봇의 오늘 로그에 없는 종목이라 타임라인이 없습니다. 누르면 다른 창에 종목을 표시합니다'}
            >
              <td title={`${r.name} ${r.code}`}>
                <div className="mv-name">
                  {r.name || r.code} {r.nxt && <NxtMark />}
                </div>
                <div className="mono mv-code">{r.code}</div>
              </td>
              <td className="num">
                <PriceTag code={r.code} />
              </td>
              <td>
                {draft && (r.watched || r.collector) ? (
                  <label className="check" onClick={(e) => e.stopPropagation()}>
                    <input type="checkbox" checked={draft.has(r.code)} onChange={() => toggle(r.code)} /> 대상
                  </label>
                ) : (
                  <>
                    {r.watched && <span className="tag">감시</span>}
                    {r.collector && <span className="tag">수집기</span>}
                    {r.extra && <span className="tag lock">기록</span>}
                    {r.notTarget && <span className="tag lock">대상 아님</span>}
                    {r.holdQty ? <span className="tag apply-on">보유</span> : null}
                    {r.paperEntry !== undefined && <span className="tag apply-record">가상 보유</span>}
                  </>
                )}
              </td>
              <td className={`reason res-${r.stateKind === 'none' || r.stateKind === 'info' ? '' : r.stateKind}`} title={r.stateRaw ? `${METHOD_SRC_KO[r.stateSrc]}: ${r.state}\n${r.stateRaw}` : r.state}>
                {r.stateSrc && r.stateSrc !== 'rule' && (
                  <i className="src">
                    {METHOD_SRC_KO[r.stateSrc]}
                    {r.stateMode ? ` · ${r.stateMode === 'live' ? '실제' : '가상'}` : ''}
                  </i>
                )}
                {r.state}
              </td>
              <td className="mono">{r.stateTs ? fmtKstTime(r.stateTs) : '-'}</td>
              <td className="num">{props.isRule ? `${fmtInt(r.evals)} · ${r.orders}` : `${r.evals || '-'} · ${r.signals} · ${r.orders}`}</td>
              <td className="num">
                {r.holdQty ? `${r.holdQty}주${r.holdAvg ? ` @ ${fmtInt(r.holdAvg)}` : ''}` : ''}
                {r.holdQty && r.holdPnlPct !== undefined ? <span className={pnlClass(r.holdPnlPct)}> {sp(r.holdPnlPct)}</span> : null}
                {r.holdQty && r.holdExitAt ? (
                  <span className="badge-warn" title={`봇이 ${fmtKstTime(r.holdExitAt)} 에 청산을 결정했지만 그 뒤 매도 체결 기록이 없습니다. 계좌에서 확인하세요`}>
                    {' '}
                    청산 결정 {fmtKstTime(r.holdExitAt).slice(0, 5)} · 체결 기록 없음
                  </span>
                ) : null}
                {r.paperEntry !== undefined ? `${r.holdQty ? ' · ' : ''}가상 @ ${fmtInt(r.paperEntry)}` : ''}
              </td>
              <td className="num">
                {r.buys || r.sells ? `${r.buys} / ${r.sells}` : ''}
                {r.paperBuys || r.paperSells ? <span className="muted">{`${r.buys || r.sells ? ' · ' : ''}가상 ${r.paperBuys} / ${r.paperSells}`}</span> : null}
              </td>
              <td className={`num ${pnlClass(r.sells ? r.realizedKrw : undefined)}`}>
                {r.sells ? fmtKrw(r.realizedKrw) : ''}
                {r.paperSells ? <span className={`muted ${pnlClass(r.paperNetPct)}`}>{`${r.sells ? ' · ' : ''}가상 ${sp(r.paperNetPct)}`}</span> : null}
              </td>
            </ColTr>
          ))}
          {!shown.length && (
            <ColTr cols={cols} className="nohover">
              <td colSpan={9} className="muted center">
                {props.anyRows ? '이 조건에 맞는 종목이 없습니다.' : '표시할 종목이 없습니다 (이 날짜의 봇 로그에 감시 종목이 없습니다).'}
              </td>
            </ColTr>
          )}
        </tbody>
      </table>
    </div>
  );
}

// ---- [2026-12-21] (user: VRM 매매 누르면 이 창의 VRM 매매 현황) VRM: banner + detail ---------------------------------------------

type VrmTg = { list: string[]; from: 'running' | 'stored' | 'none' | 'unknown' };
const vrmTargetsKo = (tg: VrmTg): string =>
  tg.from === 'unknown' ? '실행 중인 봇의 목록 확인 불가' : tg.from === 'none' ? '확인 불가 (서버가 VRM 대상 설정을 모름)' : `${tg.from === 'running' ? '실행 중' : '저장'}: ${tg.list.length ? `${tg.list.length}종목` : '없음 - 신규 매수 안 함'}`;

function VrmBanner(props: { vrm: VrmBoard | null; run: 'paper' | 'live' | null; running: boolean; rows: MethodRow[]; tg: VrmTg; evals: number | undefined; onClose: () => void }) {
  const dayKo = useContext(DayCtx);
  const { rows, run } = props;
  const n = (f: (r: MethodRow) => number) => rows.reduce((a, r) => a + f(r), 0);
  const targets = rows.filter((r) => !r.notTarget && !r.extra).length;
  const lastTs = rows.reduce((a, r) => Math.max(a, r.stateTs || 0), 0);
  const item = (k: string, v: ReactNode, title?: string) => (
    <div className="mv-stat" title={title}>
      <span>{k}</span>
      <b>{v}</b>
    </div>
  );
  return (
    <div className={`mv-banner m-vrm ${run ?? ''}`}>
      <div className="mv-banner-head">
        <b>VRM 매매</b>
        <i className={`tl-mode ${run === 'live' ? 'live' : 'paper'}`}>{run === 'live' ? '실전' : '가상'}</i>
        <button type="button" className="mv-x" title="종합 현황으로" onClick={props.onClose}>
          ×
        </button>
      </div>
      <div className="mv-stats">
        {item('선택 방식', <>VRM 매매 <i className={`tl-mode ${run === 'live' ? 'live' : 'paper'}`}>{run === 'live' ? '실전 매매' : '가상 매매'}</i></>, 'VWAP 회복 모멘텀 (r038)')}
        {item('봇 상태', <span className={props.running ? 'ust-run' : 'muted'}>{props.vrm?.headline || (props.running ? '실행 중' : '실행 중 아님')}</span>, props.vrm ? `${props.vrm.eyebrow}\n${props.vrm.sub}` : undefined)}
        {item('대상', `${targets}종목`, vrmTargetsKo(props.tg))}
        {run === 'live'
          ? item(dayKo, <>신호 {n((r) => r.signals)} · 주문 {n((r) => r.orders)} · 보유 {rows.filter((r) => r.holdQty).length}</>, 'VRM 실전 기록 (봇 로그 기준). 체결 · 손익은 VWAP 실전 장부에 함께 기록됩니다')
          : item(dayKo, <>가상 매수 {n((r) => r.paperBuys)} · 청산 {n((r) => r.paperSells)} · 보유 {rows.filter((r) => r.paperEntry !== undefined).length}</>, 'VRM 가상 매매 장부 기준 (실제 주문 없음)')}
        {item('마지막 갱신', <span className="mono">{lastTs ? fmtKstTime(lastTs) : '-'}</span>, '봇이 VRM 에 대해 마지막으로 남긴 기록 시각')}
        {item('봉별 판정', props.evals !== undefined ? `${fmtInt(props.evals)}행` : '-', '오늘 VRM 이 1분봉마다 남긴 판정 기록 수')}
      </div>
    </div>
  );
}

function VrmDetail(props: {
  vrm: VrmBoard | null;
  run: 'paper' | 'live' | null;
  rows: MethodRow[];
  side: SideData;
  tg: VrmTg;
  filter: MethodRowFilter;
  setFilter: (f: MethodRowFilter) => void;
  cols: ColWidths;
  selected: string | null;
  go: Go;
  inSnap: (code: string) => boolean;
}) {
  const { rows, run } = props;
  const listRows = onlyTargets(rows);
  const shown = filterMethodRows(listRows, props.filter);
  const lastTs = rows.reduce((a, r) => Math.max(a, r.stateTs || 0), 0);
  return (
    <div className="mv-detail">
      <aside className="method-side m-vrm">
        <section>
          <h5>기본 정보 &amp; 규칙</h5>
          <dl>
            <dt>방식</dt>
            <dd>
              <b>VRM 매매</b> <span className={`tl-mode ${run === 'live' ? 'live' : 'paper'}`}>{run === 'live' ? '실전' : '가상'}</span>
            </dd>
            <dt>상태</dt>
            <dd title={props.vrm?.sub}>
              {props.vrm?.headline || '-'}
              {props.vrm?.pending ? <span className="badge-warn"> 저장값 다름 → 재시작 후 적용</span> : null}
            </dd>
            <dt>대상 종목</dt>
            <dd>{vrmTargetsKo(props.tg)}</dd>
            <dt>마지막 기록</dt>
            <dd className="mono">{lastTs ? fmtKstTime(lastTs) : '-'}</dd>
            <dt>봉별 판정</dt>
            <dd>{props.side.evals ? `${fmtInt(props.side.evals.total)}행` : '-'}</dd>
          </dl>
        </section>
        <section>
          <h5>매매 설정 &amp; 규칙</h5>
          <ul className="mv-bullets">
            <li>VWAP 회복 모멘텀 신호로 매수합니다 (r038).</li>
            <li>대상: VWAP 대상을 따르고 {staysHere() ? '관심종목 VRM 탭으로 더합니다' : 'AutoBotHtsH 관심종목 VRM 탭에서 더할 수 있습니다'}. 목록이 비면 신규 매수하지 않습니다.</li>
            {run === 'live' ? <li>실전 주문은 VWAP 실전 한도 · 장부를 함께 씁니다 (체결 · 손익은 VWAP 실전에 기록).</li> : <li>가상 매매: 실제 주문 없이 장부에만 기록합니다.</li>}
            <li>켜고 끄기 · 가상 / 실전 전환: 제어 창 VRM 카드 (r003 재시작 후 적용).</li>
          </ul>
        </section>
      </aside>
      <ProcessPanel side="vrm" method="vrm" rows={rows} selected={props.selected} buyConds={[]} condFromRunning={false} />
      <div className="method-main">
        <section className="mv-targets">
          <div className="mv-targets-head">
            <h4 title="VRM 의 대상 종목과 그 기록만 보여 줍니다">감시 대상 종목 현황 (VRM {run === 'live' ? '실전' : '가상'})</h4>
            <span className="muted small">대상 {listRows.filter((r) => !r.notTarget && !r.extra).length}종목 · {vrmTargetsKo(props.tg)}</span>
          </div>
          <p className="muted small method-line">
            대상 바꾸기: 대상 구성(VWAP)의 "항상 포함" 또는 {staysHere() ? '관심종목 VRM 탭' : 'AutoBotHtsH 관심종목 VRM 탭'} → 구성 적용 → r003 재시작.{' '}
            {staysHere() ? '행을 누르면 다른 창에 종목 표시.' : '행을 누르면 타임라인에서 그 종목을 봅니다.'}
          </p>
          <div className="toolbar method-bar">
            <div className="mv-pills">
              {FILTERS.map((f) => (
                <button key={f} type="button" className={props.filter === f ? 'on' : ''} onClick={() => props.setFilter(f)}>
                  {METHOD_FILTER_KO[f]} {filterMethodRows(listRows, f).length}
                </button>
              ))}
            </div>
          </div>
          <RowsTable rows={shown} anyRows={rows.length > 0} cols={props.cols} isRule={false} draft={null} toggle={() => undefined} selected={props.selected} onRow={(code) => props.go(code, 'auto')} inSnap={props.inSnap} />
        </section>
      </div>
    </div>
  );
}

// ---- one method ---------------------------------------------------------------------------------------------------------------

const exitText = (st: PaperExitState | undefined, zero: string): { text: string; pending: boolean } | null => {
  if (!st) return null;
  const v = (k: 'tp' | 'sl' | 'horizon') => st[k].running ?? st[k].effective;
  const f = (k: 'tp' | 'sl' | 'horizon', pre: string, unit: string) => (v(k) > 0 ? `${pre}${v(k)}${unit}` : zero);
  return { text: `익절 ${f('tp', '+', '%')} · 손절 ${f('sl', '-', '%')} · 보유 ${f('horizon', '', '분')}`, pending: st.tp.pending || st.sl.pending || st.horizon.pending };
};

function MethodDetail(props: {
  method: TradeStrategy;
  rows: MethodRow[];
  totals: MethodTotals;
  /** [2026-12-21] the tile the rows follow (its tag: 가상 / 실전 / Normal ...), '' = the method's rows */
  unitTag?: string;
  filter: MethodRowFilter;
  setFilter: (f: MethodRowFilter) => void;
  cols: ColWidths;
  fillCols: ColWidths;
  liveNow: boolean;
  connected: boolean;
  busy: boolean;
  botRunning: boolean | null;
  hostKey: string;
  lastTs: number;
  side: SideData | null;
  go: Go;
  inSnap: (code: string) => boolean;
  onSaved: () => void;
}) {
  const { method, rows, totals, cols, fillCols, liveNow } = props;
  const dayKo = useContext(DayCtx);
  const snap = useStore((s) => s.snapshot);
  const control = useStore((s) => s.control);
  const conditions = useStore((s) => s.conditions);
  const selected = useStore((s) => s.selected);
  const openResults = useStore((s) => s.openResults);
  const side: Exclude<SideStrategy, 'vrm'> | null = method === 'rule' ? null : method;
  const mode = useMemo(() => strategyModes(control)[method], [control, method]);
  // [2026-11-30] "제세금 포함" like the summary
  const net = useStore((s) => s.feesIncluded);
  const trades = useMemo(() => netTrades(snap?.trades || [], net), [snap, net]);
  const fills = useMemo(() => trades.filter((t) => strategyOfTrade(t) === method).sort((a, b) => b.ts - a.ts), [trades, method]);
  const daySum = useMemo(() => strategySummary(trades)[method], [trades, method]);

  const blockNote = (() => {
    if (!side) return null;
    // (Codex 6th re-review) the live day: this run's lines only (an earlier run's block line is not "now")
    const notes = runNotes(snap?.strategyNotes, liveNow ? runStartMs(control.status) : 0).filter((n) => n.strategy === side && n.mode === 'live');
    const last = notes[notes.length - 1];
    const ref = snap?.lastLineTs || 0;
    return last && last.kind === 'blocked' && ref - last.lastTs <= BLOCK_NOTE_FRESH_MS ? last : null;
  })();
  // the bot's fill ledger is its state NOW: shown on the live day only (not beside a past day's numbers)
  const liveSum = !liveNow ? null : method === 'edge' ? parseEdgeLiveSummary(control.status) : method === 'vwap' ? parseVwapLiveSummary(control.status) : null;
  const limits = method === 'edge' ? control.edgeLiveLimits : method === 'vwap' ? control.vwapLiveLimits : undefined;
  const maxEntries = limits ? limits.entries.running ?? limits.entries.effective : null;
  // [2026-12-06] Edge AI: the model's label (chosen by the server's g062, trained by g014) - not set in the app any more
  const edgeLearned = method === 'edge' ? edgeExitLearnedText(peek<EdgeModelInfo | null>('control:edge')) : null;
  // [2026-12-12] (user) the Edge AI paper buys use the trailing rule (server status trail); live Edge orders keep the learned label
  const edgeTrail = method === 'edge' ? splitRuleText(props.side?.pst?.splitExit)?.replace('청산: ', '') ?? trailRuleText(props.side?.pst?.trail) ?? paperFixedExitText(props.side?.pst) : null;
  const exits =
    method === 'edge'
      ? {
          text: edgeTrail
            ? `가상 매매: ${edgeTrail} · 실주문: ${edgeLearned ? `${edgeLearned} (학습 값)` : '학습 값 (모델 정보 없음)'}`
            : edgeLearned ? `${edgeLearned} (학습 값)` : '학습 값 (모델 정보 없음)',
          pending: false,
        }
      : exitText(method === 'rule' ? control.ruleExit : control.vwapExit, method === 'rule' ? '적용 안 함' : '-');
  const traceNote =
    side && liveNow && (mode.live || mode.paper) && props.side?.evals && props.side.evals.total === 0
      ? '오늘 봉별 판정 기록이 없습니다 (2026-11-27 이후 버전의 r003 이 장중에 판정한 1분봉부터 쌓입니다).'
      : '';

  // ---- target symbols of this method ----
  const tg = control.targets?.[method];
  const inUse = targetsInUse(tg, props.botRunning);
  const [draft, setDraft] = useState<Set<string> | null>(null);
  const [tgMsg, setTgMsg] = useState('');
  const [saving, setSaving] = useState(false);
  const methodRef = useRef(method);
  methodRef.current = method;
  const canEdit = liveNow && props.connected && !props.busy && !saving && !!tg;
  useEffect(() => {
    setDraft(null);
    setTgMsg('');
  }, [method]);
  // [Codex review] a draft does not outlive the live day: on a past day / replay / lost connection it is dropped
  useEffect(() => {
    if (!liveNow || !props.connected) setDraft(null);
  }, [liveNow, props.connected]);
  const watchedCodes = useMemo(() => rows.filter((r) => r.watched || r.collector).map((r) => r.code), [rows]);
  const startEdit = () => setDraft(new Set(tg && tg.effective.length ? tg.effective : watchedCodes));
  const toggle = (code: string) =>
    setDraft((d) => {
      const n = new Set(d || []);
      if (n.has(code)) n.delete(code);
      else n.add(code);
      return n;
    });
  const draftOutside = draft ? [...draft].filter((c) => !watchedCodes.includes(c)).sort() : [];
  // [2026-12-21] (user) only this method's targets (+ what it holds); picking targets shows every watched symbol
  const listRows = draft ? rows : onlyTargets(rows);
  const shown = filterMethodRows(listRows, props.filter);
  const saveTargets = async () => {
    if (!draft || !tg || !canEdit) return;
    const forMethod = method;
    const list = targetListToStore(draft, watchedCodes);
    if (list.join(',') === tg.effective.join(',')) return setDraft(null);
    const text = list.length
      ? `${TRADE_STRATEGY_KO[method]}의 대상 종목을 ${list.length}종목으로 지정합니다.\n\n${list.join(', ')}\n\n이 방식은 지정한 종목만 새로 삽니다. 이미 산 종목의 매도 · 청산은 그대로 계속됩니다.` +
        (method === 'rule' ? '\n규칙 매매 대상에서 빠진 종목도 Edge AI / VWAP 매매가 켜져 있으면 그 방식이 살 수 있습니다.' : '') +
        (method === 'edge' ? '\nEdge AI 가상 매매의 수집기 종목도 지정한 종목만 새로 삽니다.' : '')
      : `${TRADE_STRATEGY_KO[method]}의 대상 종목 지정을 해제합니다 (전체 = 지금까지처럼 감시 종목 전부).\n\n모두 선택했거나 모두 해제하면 "전체"로 저장됩니다.`;
    if (!window.confirm(`${text}\n\nr003 재시작 후부터 적용됩니다. 저장할까요?`)) return;
    const key = METHOD_TARGET_KEYS[forMethod];
    setSaving(true);
    let r;
    try {
      r = await window.api.ctlSet({ [key]: list }, { quick: true });
    } finally {
      setSaving(false);
    }
    if (methodRef.current !== forMethod) return; // the answer of another method's save: this page's draft is not touched
    const rej = r.data?.rejected?.[key];
    if (!r.ok || rej) return setTgMsg(`저장하지 못했습니다: ${rej || r.error || '알 수 없는 오류'}`);
    setTgMsg('저장했습니다 (r003 재시작 후 적용)');
    setDraft(null);
    props.onSaved();
  };
  const th = (i: number, label: string, cls = '', title?: string) => (
    <th className={cls} title={title}>
      {label}
      <ColGrip cols={cols} i={i} />
    </th>
  );
  const buyConds = method === 'rule' ? [...(conditions?.buy || [])].sort((a, b) => a.order - b.order) : [];
  const condFromRunning = buyConds.some((c) => c.apply_running !== undefined && c.apply_running !== null);
  const exitBullets = exits ? exits.text.split(' · ').filter(Boolean) : [];

  return (
    <div className="mv-detail">
      <aside className={`method-side m-${method}`}>
        <section>
          <h5>기본 정보 &amp; 규칙</h5>
          <dl>
            <dt>방식</dt>
            <dd>
              <b>{TRADE_STRATEGY_KO[method]}</b> <span className={`tl-mode ${mode.live ? 'live' : mode.paper ? 'paper' : 'off'}`}>{strategyModeKo(mode)}</span>
            </dd>
            <dt>기준</dt>
            <dd>
              {mode.fromRunning ? '실행 중인 봇' : '저장된 설정 (봇 꺼짐)'}
              {mode.pending ? <span className="badge-warn"> 저장값 다름 → 재시작 후 적용</span> : null}
            </dd>
            <dt>대상 종목</dt>
            <dd>
              {tg ? (
                <>
                  {inUse.from === 'running' ? `실행 중: ${targetsKo(inUse.list)}` : inUse.from === 'unknown' ? `실행 중: 확인 불가 · 저장: ${targetsKo(tg.effective)}` : `저장: ${targetsKo(inUse.list)}`}
                  {tg.pending && inUse.from === 'running' ? <span className="badge-warn"> 저장: {targetsKo(tg.effective)} → 재시작 후 적용</span> : null}
                </>
              ) : (
                <span className="muted">확인 불가 (서버가 대상 종목 설정을 모름)</span>
              )}
            </dd>
            <dt>마지막 기록</dt>
            <dd className="mono">{props.lastTs ? fmtKstTime(props.lastTs) : '-'}</dd>
            {side && (
              <>
                <dt>봉별 판정</dt>
                <dd>{props.side?.evals ? `${fmtInt(props.side.evals.total)}행 (${dayKo})` : '-'}</dd>
              </>
            )}
            {method === 'edge' && props.side?.pst?.modelId && (
              <>
                <dt>모델</dt>
                <dd className="mono" title="가상 러너 상태 파일의 모델 · 기준 확률">
                  {props.side.pst.modelId}
                  {props.side.pst.threshold !== undefined ? ` · 기준 ${props.side.pst.threshold.toFixed(3)}` : ''}
                </dd>
              </>
            )}
          </dl>
        </section>

        <section>
          <h5>
            매매 설정 &amp; 규칙 <i>실행 값 (없으면 저장값)</i>
          </h5>
          <ul className="mv-bullets">
            {exitBullets.length ? exitBullets.map((b, i) => <li key={i}>{b}</li>) : <li className="muted">청산 기준 확인 불가</li>}
            <li>{mode.live ? '실전 주문' : mode.paper ? '가상 매매 전용 (실제 주문 없음)' : '매매 꺼짐'}</li>
            {/* [2026-12-24] (user) the running Edge AI regular buy window (r022 status entry_window = r001 EDGE_ENTRY_START / _END) */}
            {method === 'edge' && props.side?.pst?.entryWindow ? (
              <li title="세부 설정 > 매수 시간 (정규장) 에서 바꿉니다 (r003 재시작 후 적용)">
                정규장 매수 {props.side.pst.entryWindow[0]}~{props.side.pst.entryWindow[1]} (끝 시각부터 새 매수 안 함)
              </li>
            ) : null}
          </ul>
          {exits?.pending ? <p className="badge-warn">재시작 후 적용되는 값이 있습니다</p> : null}
          {method === 'rule' && conditions?.sell?.length ? <p className="muted small">매도 조건 {conditions.sell.length}개 (규칙 파이프라인 · 세부 설정에서 확인)</p> : null}
          {side && <p className="muted small">남으면 15:20 장 마감 청산 (봇 규칙)</p>}
        </section>

        {side && (
          <section>
            <h5>
              매매 제한 <i>실제 주문 한도</i>
            </h5>
            {limits ? (
              <dl>
                {EDGE_LIVE_LIMIT_KINDS.map((k) => (
                  <span key={k} className="dl-row">
                    <dt>{EDGE_LIVE_LIMIT_KO[k]}</dt>
                    <dd>
                      {k === 'entries' && liveSum ? `${liveSum.entries} / ` : ''}
                      {fmtInt(limits[k].running ?? limits[k].effective)}
                      {EDGE_LIVE_LIMIT_UNIT[k]}
                      {limits[k].pending ? <span className="badge-warn"> 대기</span> : null}
                    </dd>
                  </span>
                ))}
              </dl>
            ) : (
              <p className="muted small">확인 불가</p>
            )}
          </section>
        )}

        <section>
          <h5>{dayKo} 성과</h5>
          <dl>
            <dt>실전</dt>
            <dd>
              매수 {daySum.buys} · 매도 {daySum.sells}
              {daySum.sells ? ` · ${daySum.wins}승 ${daySum.sells - daySum.wins}패` : ''}
            </dd>
            <dt>실현 손익{net ? ' (제세금 포함)' : ''}</dt>
            <dd className={pnlClass(daySum.sells ? daySum.pnlKrw : undefined)}>{daySum.sells ? fmtKrw(daySum.pnlKrw) : '-'}</dd>
            {side && (
              <>
                <dt>신호 · 주문</dt>
                <dd>
                  {totals.signals} · {totals.orders}
                </dd>
                <dt>가상</dt>
                <dd>
                  매수 {totals.paperBuys} · 청산 {totals.paperSells} · 보유 {totals.paperHolding}
                </dd>
                {method === 'edge' &&
                  (['60t', '1m'] as const).map((b) => {
                    // [2026-12-31] the two paper books, side by side
                    const ts = (props.side?.paperTrades || []).filter((t) => t.basis === b);
                    const done = ts.filter((t) => t.exitTs !== undefined);
                    const avg = done.reduce((a, t) => a + (t.netPct ?? 0), 0) / (done.length || 1);
                    return (
                      <span key={b} className="dl-row">
                        <dt>└ {EDGE_BASIS_VIEW_KO[b]}</dt>
                        <dd title="이 판정 봉의 가상 장부: 매수 / 청산 건수, 청산한 거래의 평균 순수익률">
                          매수 {ts.length} · 청산 {done.length}
                          {done.length ? <i className={pnlClass(avg)}> 평균 {sp(avg)}</i> : null}
                        </dd>
                      </span>
                    );
                  })}
              </>
            )}
          </dl>
          <div className="chips">
            <button type="button" className="chip link" onClick={() => (method === 'rule' ? window.dispatchEvent(new Event('rule-settings')) : window.dispatchEvent(new CustomEvent('strategy-settings', { detail: method })))}>
              세부 설정 →
            </button>
            <button type="button" className="chip link" onClick={() => openResults(method, 'live')}>
              실제 결과 →
            </button>
            {side && (
              <button type="button" className="chip link" onClick={() => openResults(side, 'paper')}>
                가상 결과 →
              </button>
            )}
          </div>
        </section>
      </aside>

      <ProcessPanel side={side} method={method} rows={rows} selected={selected} buyConds={buyConds} condFromRunning={condFromRunning} />

      <div className="method-main">
        {(blockNote || liveSum || traceNote) && (
          <div className="method-notes">
            {blockNote && (
              <span className="badge-warn" title={`봇 로그 그대로: "신규 매수 중단 | ${blockNote.text}" - 처음 ${fmtKstTime(blockNote.ts)}, 마지막 ${fmtKstTime(blockNote.lastTs)} 기록`}>
                봇 기록 {fmtKstTime(blockNote.ts).slice(0, 5)}~{fmtKstTime(blockNote.lastTs).slice(0, 5)} 신규 매수 중단: {blockReasonKo(blockNote.text)}
              </span>
            )}
            {liveSum && (
              <span className={liveSum.unpricedSells > 0 ? 'badge-warn' : 'muted small'} title="봇의 체결 장부 기준 (직접 매도한 전략 보유분은 들어가지 않습니다)">
                체결 장부: {edgeLiveSummaryText(liveSum, maxEntries)}
              </span>
            )}
            {traceNote && <span className="muted small">{traceNote}</span>}
          </div>
        )}

        {/* [2026-12-21] (user) 대상 구성 + 감시 대상 종목 현황 = one panel; the table lists this method's targets (and what it holds) */}
        <section className="mv-targets">
          <div className="mv-targets-head">
            <h4 title="위에서 고른 타일(실전 / 가상)의 대상 종목과 그 기록만 보여 줍니다">
              감시 대상 종목 현황{props.unitTag ? ` (${TRADE_STRATEGY_SHORT[method]} ${props.unitTag})` : ''}
            </h4>
            <span className="muted small">대상 {listRows.filter((r) => !r.notTarget && !r.extra).length}종목{draft ? ' · 대상 지정 중 (감시 종목 전체 표시)' : ''}</span>
          </div>
          <TargetCompose method={method} enabled={liveNow && props.connected} hostKey={props.hostKey} onApplied={props.onSaved} />

        <div className="toolbar method-bar">
          <div className="mv-pills">
            {FILTERS.map((f) => (
              <button key={f} type="button" className={props.filter === f ? 'on' : ''} onClick={() => props.setFilter(f)}>
                {METHOD_FILTER_KO[f]} {filterMethodRows(listRows, f).length}
              </button>
            ))}
          </div>
          {draft ? (
            <>
              <button type="button" onClick={() => setDraft(new Set([...watchedCodes, ...draftOutside]))}>
                전체 선택
              </button>
              <button type="button" onClick={() => setDraft(new Set())}>
                전체 해제
              </button>
              <button type="button" className="primary" disabled={!canEdit} onClick={() => void saveTargets()}>
                대상 저장 ({targetListToStore(draft, watchedCodes).length || '전체'})
              </button>
              <button type="button" onClick={() => setDraft(null)}>
                취소
              </button>
            </>
          ) : (
            <button type="button" disabled={!canEdit} title={tg ? '이 방식이 새로 살 종목을 고릅니다 (저장되는 설정, r003 재시작 후 적용)' : '서버가 대상 종목 설정을 모릅니다 (봇 코드 갱신 필요)'} onClick={startEdit}>
              대상 종목 지정
            </button>
          )}
          {tgMsg && <span className="muted small">{tgMsg}</span>}
        </div>
        {draft ? (
          <p className="muted small method-line">
            "구분" 칸의 체크로 고릅니다. 모두 선택하거나 모두 해제하면 "전체(지정 없음)"로 저장됩니다. 감시목록(r004)에 없는 종목은 지정해도 봇이 보지 않습니다.
            {draftOutside.length ? (
              <>
                {' '}
                감시 종목이 아닌 저장 코드:{' '}
                {draftOutside.map((c) => (
                  <button key={c} type="button" className="chip" title="누르면 목록에서 뺍니다" onClick={() => toggle(c)}>
                    {c} ×
                  </button>
                ))}
              </>
            ) : null}
          </p>
        ) : (
          <p className="muted small method-line">
            {TARGET_NOTE[method]} 행을 누르면 타임라인({TRADE_STRATEGY_KO[method]} 탭).
          </p>
        )}
        <RowsTable
          rows={shown}
          anyRows={rows.length > 0}
          cols={cols}
          isRule={method === 'rule'}
          draft={draft}
          toggle={toggle}
          selected={selected}
          onRow={(code) => props.go(code, method)}
          inSnap={props.inSnap}
        />
      </section>

        <div className="toolbar method-bar">
          <h4>{dayKo} 실제 체결 ({TRADE_STRATEGY_KO[method]})</h4>
          <span className="muted small">
            최근 {Math.min(fills.length, 8)}건 / 전체 {fills.length}건
          </span>
        </div>
        <div className="table-wrap">
          <ColReset cols={fillCols} />
          <table {...colTable(fillCols, 'grid compact')}>
            <ColGroup cols={fillCols} />
            <thead>
              <ColTr cols={fillCols} head>
                {['시각', '종목', '구분', '가격', '수량', '사유', '손익'].map((h, i) => (
                  <th key={h} className={i === 3 || i === 4 || i === 6 ? 'num' : ''}>
                    {h}
                    <ColGrip cols={fillCols} i={i} />
                  </th>
                ))}
              </ColTr>
            </thead>
            <tbody>
              {fills.slice(0, 8).map((t, i) => (
                <ColTr cols={fillCols} key={`${t.code}-${t.ts}-${i}`} onClick={() => props.go(t.code, method)}>
                  <td className="mono">{fmtKstTime(t.ts)}</td>
                  <td>
                    <span className="mono">{t.code}</span> {t.name}
                  </td>
                  <td className={t.side === 'BUY' ? 'gain' : 'loss'}>{t.hand ? '직접 매도' : t.side === 'BUY' ? '매수' : '매도'}</td>
                  <td className="num" title={t.approx ? '체결 기록이 없어 주문가로 표시 (주문번호로 이은 거래)' : undefined}>
                    {t.approx ? '≈ ' : ''}
                    {fmtInt(t.price)}
                  </td>
                  <td className="num">{fmtInt(t.qty)}</td>
                  <td className="reason" title={t.reason}>
                    {sideExitKo(t.reason) || reasonKo(t.reason) || t.reason}
                  </td>
                  <td className={`num ${pnlClass(t.pnlKrw)}`}>{t.side === 'SELL' ? fmtKrw(t.pnlKrw) : ''}</td>
                </ColTr>
              ))}
              {!fills.length && (
                <ColTr cols={fillCols} className="nohover">
                  <td colSpan={7} className="muted center">
                    {dayKo} 이 방식의 실제 체결이 없습니다.
                  </td>
                </ColTr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
