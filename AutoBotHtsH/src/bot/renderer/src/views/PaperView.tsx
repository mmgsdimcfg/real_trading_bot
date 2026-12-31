/*
 * Update log
 * - [2026-12-13] type=fix - (Codex / Antigravity 9th re-review) the rule paper line from rulePaperModeLine (a running bot without
 *   the value = '확인 안 됨', the Edge AI-only mode = off, badge lit only with new paper buys); the reading-again badge title says
 *   the real hold; a stale status may also be a status file the bot could not write
 * - [2026-12-13] type=fix - (Codex / Antigravity 8th re-review) the rule paper mode line follows strategyModes (the real rule buys
 *   on: no new paper buy, only the open paper holdings close - was "실제 + 가상 매매 진행 중"); the restore_pending badge on every tab
 * - [2026-12-13] type=fix - (Codex 7th re-review) rule paper status restore_pending: "가상 장부를 다시 읽는 중" (not "the bot stopped")
 * - [2026-12-12] type=feat - (user) Edge AI paper trailing exits: the status line shows the rule (server status trail), a trade
 *   with a part sold before shows "(50% <price> 선매도)" next to the exit reason
 * - [2026-12-09] type=fix - (user 2026-12-09) 가상 매매 대상 합계 = 오늘 전체 (청산 내역 합계 + 가상 보유 합계): it summed only
 *   the rows below (a closed symbol by its last trade, the symbols that left the list not at all) and showed +28,554원 next to
 *   청산 -48,857원 / 보유 -1,772원
 * - [2026-12-09] type=feat - (user 2026-12-09) 가상 매매 대상 / 가상 보유 / 청산 내역 are three tabs (one shown at a time, the
 *   choice kept in localStorage autoboth.paperSec); the counts are on the tab buttons
 * - [2026-12-08] type=feat - (user 2026-12-08) VWAP book 대상 표: the 확률 cell of a limit-wait / held symbol shows the Edge AI
 *   probability of its last VWAP signal bar ("E"); stage 'limit' reads 보유·매수 상한 도달 (새 매수 안 함)
 * - [2026-12-08] type=feat - (user 2026-12-08) VWAP 매매 book: its trades have no probability, so the bands (and the 확률 columns)
 *   use the Edge AI probability r003 computed on the VWAP signal bar (strategy_eval_vwap edge_prob, r022 score_now; the row at or
 *   before the buy within 15 min - edgeProbAt); cut = edge_thr. useVwapEdgeProbs / ProbBandTable are used by 매매 결과 too
 * - [2026-12-08] type=feat - (user 2026-12-08) 가상 보유 too: the held positions by buy probability band at the current price
 *   (ProbBandTable shared with 청산 내역)
 * - [2026-12-08] type=feat - (user 2026-12-08) 청산 내역: win rate by buy probability band (0.02 wide) above the table - count,
 *   wins / losses, win rate, mean rate, KRW sum; the band holding the current cut is marked
 * - [2026-12-08] type=feat - (user 2026-12-08) 청산 내역: 매수 확률 (the model's probability at the buy) right after 종목, its mean in
 *   the sum row (width key paperDoneCols3)
 * - [2026-12-08] type=feat - (user 2026-12-08: 청산 내역에 손익 금액이 안 보인다) 수익률 / 손익 columns right after 매도가 (were the
 *   last two, off screen in a narrow window or a large font; width key paperDoneCols2), the day's KRW sum beside the 청산 내역 title
 * - [2026-12-08] type=feat - (user) status line shows "시간 청산 꺼짐" instead of the horizon when r001 EDGE_TIME_EXIT is off
 * - [2026-11-23] type=feat - NXT sessions: a tag (NXT 장전 / NXT 장후) on trades opened there, their buy windows on the status line
 * - [2026-11-12] type=feat - 가상 매매 tab: the Edge-AI-only paper trades of the viewed day (server r022, no orders) - whether the
 *   running bot has the mode on, the day summary (closed / open, wins, sum and mean net %), the open virtual positions with the
 *   current price and the unrealized %, and the closed trades (newest first). Re-read with every snapshot while the day is live
 * - [2026-11-18] type=perf - The day's last answer is shown at once when the tab is opened again (dataCache), then refreshed
 * - [2026-11-19] type=feat - Tick collector symbols are paper-traded too (server r022 group "collector", separate limits): a
 *   전체 / 감시 종목 / 수집기 종목 switch filters the summary and both tables, collector trades carry a "수집기" tag. Their current
 *   price is not in the bot's quote log (the bot does not poll them) - shown as "-"
 * - [2026-11-19] type=feat - 가상 매매 대상 (user 2026-11-19): every symbol the paper runner looks at, from the server's
 *   edge_only_status_<date>.json (r022, every 5 s) - group, current price, last 1-minute bar, the outcome of its last evaluation
 *   and the probability against the threshold; per group the open / entry counts against their limits. Follows the group switch.
 *   The status price also fills the current price of open collector positions (was "-")
 * - [2026-11-20] type=feat - 가상 매매 대상 table: 매수가 and 수익률 next to 현재가 (user 2026-11-20) - a virtual holding shows its buy
 *   price and the return at the current price; a symbol sold today shows its last trade's buy price and net return (청산); none = -
 * - [2026-11-20] type=feat - 수익금 (KRW) next to the returns (user 2026-11-20): virtual trades have no quantity, so the amount is what the
 *   real bot would have made - floor(MAX_ORDER_AMOUNT_KRW / buy price) shares (the bot's per-order budget, read once from the connected
 *   host's settings, 500,000 when it cannot be read): 대상 / 가상 보유 = at the current price (before costs), 청산 = net of costs;
 *   순손익 합계 shows the KRW sum too. 마지막 판단 says only "가상 보유 중" (the buy price has its own column). The view scrolls
 *   (it was cut off when the list grew)
 * - [2026-11-20] type=feat - 수량 and 총매수액 next to 매수가 in all three tables (the same sizing: shares x buy price)
 * - [2026-11-20] type=feat - Double click on a row shows the symbol in the other windows (showCode: AutoBotHtsH chart / current price /
 *   stock info / news, AutoBotH the 차트 tab); a single click still opens the timeline
 * - [2026-11-20] type=feat - 순손익 합계 shows the traded amounts under it (user 2026-11-20): 매수 (shares x buy price) and 매도 (shares x
 *   sell price, before costs) of the closed trades - 순손익 = 매도 - 매수 - commission and tax
 * - [2026-11-20] type=feat - 오늘 매수 / 상한 card (user 2026-11-20): the day's virtual buys against the daily limit per group (server
 *   status file), marked when the limit is reached (no more buys that day). Follows the group switch
 * - [2026-11-20] type=feat - 순손익 합계 = average % and the KRW sum (user 2026-11-20): the % was the sum of the trades' % (-35.60% next to
 *   -170,670원 of 10.8 M bought); now the KRW sum over the bought amount, so % and 원 agree. The 거래당 평균 card is gone (its simple mean
 *   is in the tooltip). The 매수 / 매도 line stays on one line
 * - [2026-11-20] type=feat - 'new paper buys off (candidates only)' badge when the server runs log-only (EDGE_ONLY_LOG_ONLY)
 * - [2026-11-25] type=feat - 청산 사유 정규장 종가 청산 / NXT 마감 청산, (추정) when the close used the last price seen
 * - [2026-11-25] type=feat - the exits line says when they were set by hand (server model_label differs) and shows the model's
 * - [2026-11-27] type=feat - Column widths adjustable by dragging a header edge (useColWidths; double click / 열 너비 초기화 = default)
 * - [2026-11-30] type=feat - "제세금 포함" (user 2026-11-30, the switch shared with 보유 현황 / 매매 결과 / 매매 방식 현황): on = the
 *   logged net results and open positions net of the selling costs; off = before costs (paperTradesFor / paperEval)
 */

import { splitRuleText } from '../../../shared/edgePlan';
import { useEffect, useMemo, useState } from 'react';
import { useStore } from '../store';
import { ColGrip, ColGroup, ColReset, colTable, useColWidths, ColTr } from '../components/useColWidths';
import { NxtTag } from '../components/NxtTag';
import { fmtInt, fmtKrw, fmtPct, pnlClass } from '../lib';
import { feeLabel, pnlKrw as calcPnlKrw, pnlPct as calcPnlPct } from '../../../shared/fees';
import { fmtKstTime } from '../../../shared/time';
import { botRunningOf, rulePaperModeLine } from '../../../shared/strategy';
import { targetsInUse } from '../../../shared/methodUnits';
import {
  PAPER_EXIT_KO,
  trailRuleText,
  PAPER_GROUP_KO,
  PAPER_SESSION_KO,
  paperStageText,
  unseenTargets,
  paperAsOf,
  paperEval,
  paperOpenPx,
  paperSummary,
  paperTradesFor,
  probBuckets,
  edgeProbAt,
  type ProbBucket,
  sortStatusRows,
  type PaperGroup,
  type PaperStatus,
  type PaperTrade,
  edgeCutText,
  paperExploring,
  PAPER_VIEW_BOOKS,
  PAPER_VIEW_BOOK_KO,
  EDGE_BASIS_VIEW_KEY,
  EDGE_BASIS_VIEW_KO,
  edgeBasisViewOf,
  edgeBookOf,
  type EdgeBasisView,
  ruleVariantOf,
  type PaperBook,
  type PaperViewBook,
  type RuleVariant,
  RULE_VARIANTS,
  RULE_VARIANT_KO,
} from '../../../shared/paper';
import {
  RULE_PAPER_STAGE_KO,
  rulePaperFees,
  rulePaperPositions,
  type RulePaperBooks,
  type RulePaperStatus,
} from '../../../shared/ruleReplay';
import { peek, put } from '../dataCache';
import { showCode, staysHere, syncCode } from '../showCode';

/** [2026-11-20] the bot's per-order budget (r001 MAX_ORDER_AMOUNT_KRW) - virtual trades are sized like real ones for the KRW columns */
export const ORDER_KRW_DEFAULT = 500_000;
/** [2026-11-28, Codex review] per run mode (this PC / the Pi): the budget of one host is not used for the other */
const orderKrwCache = new Map<string, number>();
/** the budget read so far (the default until the host's settings were read) - 매매 결과's paper rows */
/** the per-order budget (server MAX_ORDER_AMOUNT_KRW) the paper KRW figures are worked out with: read once per connection
 *  target, ORDER_KRW_DEFAULT until it is known. `known` = it came from the host (false: the default is shown) */
export function usePaperBudget(): { krw: number; known: boolean } {
  const mode = useStore((s) => s.status.mode);
  const conn = useStore((s) => s.status.conn);
  const key = String(mode);
  const connected = conn === 'connected' || conn === 'local';
  const [v, setV] = useState<{ key: string; krw: number } | null>(() => (orderKrwCache.has(key) ? { key, krw: orderKrwCache.get(key) as number } : null));
  useEffect(() => {
    if (!connected) {
      // [Codex review] the next connection may be another host of the same run mode: its budget is read again
      orderKrwCache.delete(key);
      return setV(null);
    }
    const c = orderKrwCache.get(key);
    if (c !== undefined) return setV({ key, krw: c });
    setV(null);
    let alive = true;
    void window.api.ctlSchema(true).then((r) => {
      const k = r.ok ? r.data?.keys.find((x) => x.key === 'MAX_ORDER_AMOUNT_KRW') : undefined;
      const n = Number(k?.effective ?? k?.base);
      if (Number.isFinite(n) && n > 0) {
        orderKrwCache.set(key, n);
        if (alive) setV({ key, krw: n });
      }
    });
    return () => {
      alive = false;
    };
  }, [key, connected]);
  return v && v.key === key ? { krw: v.krw, known: true } : { krw: ORDER_KRW_DEFAULT, known: false };
}
/** shares the bot would buy at `price` with `budget` (0 = it would not buy) */
export const paperQty = (price: number | undefined, budget: number) => (price && price > 0 ? Math.floor(budget / price) : 0);
/** KRW result of a virtual trade: open = (price - buy) x qty (before costs), closed = net % of the bought amount */
export function paperKrw(entry: number | undefined, budget: number, opts: { price?: number; netPct?: number }): number | undefined {
  const q = paperQty(entry, budget);
  if (!q || !entry) return undefined;
  if (opts.netPct !== undefined) return (q * entry * opts.netPct) / 100;
  if (opts.price && opts.price > 0) return q * (opts.price - entry);
  return undefined;
}

/** [2026-11-20] traded amounts of the closed trades: buy = qty x entry, sell = qty x exit (before costs; no exit price = buy + net) */
export function paperTotals(trades: PaperTrade[], budget: number): { buy: number; sell: number } {
  let buy = 0;
  let sell = 0;
  for (const t of trades) {
    if (t.exitTs === undefined) continue;
    const q = paperQty(t.entry, budget);
    if (!q) continue;
    buy += q * t.entry;
    sell += t.exit && t.exit > 0 ? q * t.exit : q * t.entry * (1 + (t.netPct ?? 0) / 100);
  }
  return { buy, sell };
}

/** [2026-11-20] 수량 / 총매수액 cells of a virtual buy (shares the bot's budget buys at `entry`) */
function BuySize({ entry, budget }: { entry: number | undefined; budget: number }) {
  const q = paperQty(entry, budget);
  return (
    <>
      <td className="num">{q ? `${fmtInt(q)}주` : '-'}</td>
      <td className="num">{q && entry ? fmtInt(q * entry) : '-'}</td>
    </>
  );
}

const DBL_TIP = '누르면 타임라인 · 두 번 누르면 차트 등 다른 창에 이 종목 표시';

type PaperRes = { day: string; ok: boolean; trades: PaperTrade[]; error?: string };
type StatusRes = { day: string; ok: boolean; status: PaperStatus | null; error?: string };
/** a status file older than this (while the day is live) is called stale */
const STATUS_STALE_MS = 60000;

/** [2026-12-09] the three parts of the window shown one at a time (tabs) */
type PaperSec = 'targets' | 'open' | 'closed';
const PAPER_SEC_KEY = 'autoboth.paperSec';

export function PaperView() {
  const book = useStore((s) => s.paperBook);
  const pickBook = useStore((s) => s.setPaperBook);
  if (book === 'rule') return <RulePaperBookView pickBook={pickBook} />;
  return <SidePaperBookView book={book} pickBook={pickBook} />;
}

function RulePaperBookView({ pickBook }: { pickBook: (b: PaperViewBook) => void }) {
  const symCols = useColWidths('autoboth.cols.rulePaperSymCols', 10);
  const openCols = useColWidths('autoboth.cols.rulePaperOpenCols', 8);
  const doneCols = useColWidths('autoboth.cols.rulePaperDoneCols', 11);
  const snap = useStore((s) => s.snapshot);
  const status = useStore((s) => s.status);
  const control = useStore((s) => s.control);
  const openResults = useStore((s) => s.openResults);
  const quotes = useStore((s) => s.quotes);
  const select = useStore((s) => s.select);
  const setTab = useStore((s) => s.setTab);
  const net = useStore((s) => s.feesIncluded);
  const setNet = useStore((s) => s.setFeesIncluded);

  const day = snap?.date || status.date;
  const cursor = snap?.replay?.cursor ?? null;
  const tick = status.live ? snap?.generatedAt : 0;
  const storedVariant = ruleVariantOf(control.ruleVariant?.running ?? control.ruleVariant?.effective);
  const [pickedVariant, setPickedVariant] = useState<RuleVariant | null>(null);
  const variant = pickedVariant ?? storedVariant;

  const [savedSec, setSecState] = useState<PaperSec>(() => {
    const v = localStorage.getItem(PAPER_SEC_KEY);
    return v === 'open' || v === 'closed' ? v : 'targets';
  });
  const sec = cursor !== null && savedSec === 'targets' ? 'open' : savedSec;
  const setSec = (v: PaperSec) => {
    setSecState(v);
    try {
      localStorage.setItem(PAPER_SEC_KEY, v);
    } catch {
      /* storage unavailable */
    }
  };

  const bKey = `rulePaperBooks:${day}`;
  const [booksRes, setBooksRes] = useState<{ day: string; books: RulePaperBooks } | null>(() => (day ? peek<{ day: string; books: RulePaperBooks }>(bKey) || null : null));
  useEffect(() => {
    if (!day) return;
    let alive = true;
    const kept = peek<{ day: string; books: RulePaperBooks }>(bKey);
    setBooksRes(kept || null);
    void window.api.getRulePaper(day).then((books) => {
      put(bKey, { day, books });
      if (alive) setBooksRes({ day, books });
    }).catch(() => {
      if (alive && !kept) setBooksRes(null);
    });
    return () => { alive = false; };
  }, [day, tick, status.conn]); // eslint-disable-line react-hooks/exhaustive-deps

  const stKey = `rulePaperStatus:${variant}:${day}`;
  const [stRes, setStRes] = useState<{ day: string; variant: RuleVariant; ok: boolean; status: RulePaperStatus | null; error?: string } | null>(
    () => (day ? peek<{ day: string; variant: RuleVariant; ok: boolean; status: RulePaperStatus | null; error?: string }>(stKey) || null : null),
  );
  useEffect(() => {
    if (!day) return;
    let alive = true;
    const kept = peek<{ day: string; variant: RuleVariant; ok: boolean; status: RulePaperStatus | null; error?: string }>(stKey);
    setStRes(kept || null);
    void window.api.getRulePaperStatus(day, variant).then((r) => {
      if (r.ok) put(stKey, { day, variant, ...r });
      if (alive && (r.ok || !kept)) setStRes({ day, variant, ...r });
    }).catch(() => {
      if (alive && !kept) setStRes(null);
    });
    return () => { alive = false; };
  }, [day, tick, status.conn, variant]); // eslint-disable-line react-hooks/exhaustive-deps

  const pst = cursor === null && stRes && stRes.day === day && stRes.variant === variant ? stRes.status : null;
  const stale = !!pst && !!status.live && Number.isFinite(pst.asof) && Date.now() - pst.asof > STATUS_STALE_MS;
  const rawTrades = useMemo(() => {
    const rows = booksRes && booksRes.day === day ? booksRes.books[variant] ?? [] : [];
    return rows.filter((t) => cursor === null || t.ts <= cursor);
  }, [booksRes, day, variant, cursor]);
  const open = useMemo(() => rulePaperPositions(rawTrades), [rawTrades]);
  const buys = useMemo(() => rawTrades.filter((t) => t.side === 'BUY'), [rawTrades]);
  const closed = useMemo(
    () => rawTrades.filter((t) => t.side === 'SELL').map((t) => rulePaperFees(t, net)).sort((a, b) => b.ts - a.ts),
    [rawTrades, net],
  );
  const hasLive = rawTrades.some((t) => t.paperSource === 'live') || !!pst;
  const hasReplay = rawTrades.some((t) => t.paperSource === 'replay');
  const sourceBadge = hasLive ? '실시간 가상' : hasReplay ? '리플레이' : null;
  const stRows = useMemo(() => {
    const rows = pst?.symbols || [];
    return [...rows].sort((a, b) => Number(b.position) - Number(a.position) || a.code.localeCompare(b.code));
  }, [pst]);
  const statusPrice = useMemo(() => new Map((pst?.symbols || []).map((x) => [x.code, x.price])), [pst]);
  const priceOf = (code: string) => {
    const q = quotes[code];
    if (cursor !== null) return q && q.t <= cursor ? q.price : undefined;
    return q?.price ?? statusPrice.get(code);
  };
  const go = (code: string) => {
    syncCode(code);
    if (snap?.symbols.some((s) => s.code === code)) {
      select(code);
      if (!staysHere()) setTab('timeline');
    }
  };

  let closedBuyAmt = 0;
  let closedSellAmt = 0;
  let closedPnl = 0;
  let closedWins = 0;
  const byReason = new Map<string, number>();
  for (const t of closed) {
    if (t.buyPrice && t.buyPrice > 0) closedBuyAmt += t.buyPrice * t.qty;
    closedSellAmt += t.price * t.qty;
    if (Number.isFinite(t.pnlKrw as number)) {
      closedPnl += t.pnlKrw as number;
      if ((t.pnlKrw as number) > 0) closedWins += 1;
    }
    const r = t.reason || '-';
    byReason.set(r, (byReason.get(r) || 0) + 1);
  }
  const closedMeanPct = closedBuyAmt > 0 ? (closedPnl / closedBuyAmt) * 100 : undefined;
  const rulePaperMode = control.rulePaperMode;
  // [2026-12-13] (Codex / Antigravity 9th re-review) one tested function (shared/strategy rulePaperModeLine): a running bot that did
  // not report the value = '확인 안 됨' (not "not running"), the Edge AI-only mode = rule paper off; the badge lit only while new
  // paper buys really go on (was: also "on" in the Edge AI-only mode)
  const modeLine = rulePaperModeLine(control);

  return (
    <div className="paper-view">
      <div className="toolbar">
        <div className="seg" title="가상 매매 장부: Edge AI 매매 / VWAP 매매 / 규칙 매매 (서버에 따로 기록됩니다)">
          {PAPER_VIEW_BOOKS.map((b) => (
            <button key={b} type="button" className={b === 'rule' ? 'on' : ''} onClick={() => pickBook(b)}>
              {PAPER_VIEW_BOOK_KO[b]}
            </button>
          ))}
        </div>
        <span className={`badge-mode ${modeLine.on ? 'on' : ''}`}>{modeLine.text}</span>
        {sourceBadge && <span className="chip">{sourceBadge}</span>}
        {pst?.closeOnly && !stale && (
          <span className="badge-warn" title="신규 가상 매수는 멈추고 기존에 열린 규칙 가상 보유만 조건대로 청산 중입니다">
            신규 가상 매수 꺼짐 (기존 보유만 청산)
          </span>
        )}
        {/* [2026-12-13, Codex 7th re-review] r033 reads the ledger again (status restore_pending): not "the bot stopped".
            (Antigravity 8th re-review) in the toolbar: every tab (보유 / 청산 too) shows it; (Codex 9th re-review) the title says
            the real hold: the current book = every new buy, another book = its codes (every new buy while it is not even scanned) */}
        {pst?.restorePending && !stale && (
          <span className="badge-warn" title="봇이 이 가상 장부를 지금 읽지 못해 1분마다 다시 읽습니다. 지금 조건값의 장부라면 신규 가상 매수를 모두 보류합니다. 이전 조건값의 장부라면 그 장부의 열린 종목은 매수하지 않고, 그 장부의 종목 목록까지 읽지 못했으면 신규 가상 매수를 모두 보류합니다. 보유 / 손익은 마지막으로 읽은 값입니다">
            가상 장부를 다시 읽는 중 - 보유 / 손익은 마지막으로 읽은 값
          </span>
        )}
        {rulePaperMode?.pending && <span className="badge-warn">⚠ 설정이 바뀌었습니다 → r003 재시작 후 적용</span>}
        <button type="button" className="chip link" title="규칙 매매의 실제 주문 내역: 매매 결과 탭을 규칙 매매로 걸러 엽니다" onClick={() => openResults('rule', 'live')}>
          실제 매매 결과 →
        </button>
        <span className="muted">규칙 매매 조건(r005/r006) 그대로 실시간 가상 체결을 기록합니다 (r033 · 실제 주문 없음).</span>
      </div>
      <div className="toolbar">
        <div className="seg" role="group" aria-label="규칙 매매 조건값">
          {RULE_VARIANTS.map((v) => (
            <button key={v} type="button" className={variant === v ? 'on' : ''} onClick={() => setPickedVariant(v)}>
              {RULE_VARIANT_KO[v]}
            </button>
          ))}
        </div>
        <label className="check" title={`켜면 손익에서 추정 비용을 뺍니다 (${feeLabel()}) - 보유 중은 지금 판다고 본 비용. 보유 현황 / 매매 결과와 같은 설정`}>
          <input type="checkbox" checked={net} onChange={(e) => setNet(e.target.checked)} /> 제세금 포함
        </label>
      </div>
      <div className="kpis">
        <div className="kpi">
          <span>청산 / 보유</span>
          <b>{closed.length} / {open.length}</b>
        </div>
        <div className="kpi">
          <span>오늘 매수 / 청산</span>
          <b className="small">매수 {buys.length}건 · 청산 {closed.length}건</b>
        </div>
        <div className="kpi">
          <span>승률</span>
          <b>{closed.length ? `${Math.round((closedWins / closed.length) * 100)}% (${closedWins}/${closed.length})` : '-'}</b>
        </div>
        <div className="kpi">
          <span>{net ? '순손익 합계 (제세금 포함)' : '손익 합계 (비용 차감 전)'}</span>
          <b className={pnlClass(closed.length ? closedPnl : undefined)}>
            {closed.length ? `${closedMeanPct !== undefined ? `${fmtPct(closedMeanPct)} · ` : ''}${fmtKrw(closedPnl)}` : '-'}
          </b>
          {closed.length > 0 && (
            <small className="nowrap">
              매수 {fmtInt(Math.round(closedBuyAmt))}원 · 매도 {fmtInt(Math.round(closedSellAmt))}원
            </small>
          )}
        </div>
        <div className="kpi">
          <span>청산 사유</span>
          <b className="small">
            {[...byReason.entries()].map(([k, n]) => `${k} ${n}`).join(' · ') || '-'}
          </b>
        </div>
      </div>
      {cursor !== null && <p className="muted">{fmtKstTime(cursor)} 기준 규칙 가상 보유 및 청산 내역</p>}

      <div className="toolbar paper-sec">
        <div className="seg" role="tablist" aria-label="규칙 가상 매매 구역">
          {(
            [
              ['targets', `가상 매매 대상 (${stRows.length})`],
              ['open', `가상 보유 (${open.length})`],
              ['closed', `청산 내역 (${closed.length})`],
            ] as const
          ).filter(([k]) => cursor === null || k !== 'targets').map(([k, label]) => (
            <button key={k} type="button" role="tab" aria-selected={sec === k} className={sec === k ? 'on' : ''} onClick={() => setSec(k)}>
              {label}
            </button>
          ))}
        </div>
      </div>

      {sec === 'targets' && (
        <>
          <h4>
            가상 매매 대상 ({stRows.length})
            {pst && Number.isFinite(pst.asof) && <span className="muted small"> · {fmtKstTime(pst.asof)} 기준{stale ? ' (오래됨 - 봇이 멈췄거나 장외, 또는 봇이 상태 파일을 쓰지 못함 - 로그 확인)' : ''}</span>}
          </h4>
          <div className="table-wrap">
            <ColReset cols={symCols} />
            <table {...colTable(symCols, 'grid')}>
              <ColGroup cols={symCols} />
              <thead>
                <ColTr cols={symCols} head>
                  <th>종목<ColGrip cols={symCols} i={0} /></th>
                  <th className="num">현재가<ColGrip cols={symCols} i={1} /></th>
                  <th className="num">매수가<ColGrip cols={symCols} i={2} /></th>
                  <th className="num">수량<ColGrip cols={symCols} i={3} /></th>
                  <th className="num">총매수액<ColGrip cols={symCols} i={4} /></th>
                  <th className="num">평가 수익률<ColGrip cols={symCols} i={5} /></th>
                  <th className="num">평가 손익<ColGrip cols={symCols} i={6} /></th>
                  <th>상태 / 마지막 판단<ColGrip cols={symCols} i={7} /></th>
                  <th>보유<ColGrip cols={symCols} i={8} /></th>
                  <th className="num">확인 시각<ColGrip cols={symCols} i={9} /></th>
                </ColTr>
              </thead>
              <tbody>
                {stRows.map((x) => {
                  const pos = open.find((p) => p.code === x.code);
                  const px = quotes[x.code]?.price ?? x.price;
                  const evPnl = pos && px && px > 0 ? calcPnlKrw(pos.buyPrice, px, pos.qty, net) : undefined;
                  const evPct = pos && px && px > 0 ? calcPnlPct(pos.buyPrice, px, pos.qty, net) : undefined;
                  return (
                    <ColTr cols={symCols} key={x.code} onClick={() => go(x.code)} onDoubleClick={() => showCode(x.code)} title={DBL_TIP} className={x.position ? 'row-held' : undefined}>
                      <td>{x.code} {x.name} <NxtTag code={x.code} /></td>
                      <td className="num">{fmtInt(px)}</td>
                      <td className="num">{pos ? fmtInt(pos.buyPrice) : '-'}</td>
                      <td className="num">{pos ? `${fmtInt(pos.qty)}주` : '-'}</td>
                      <td className="num">{pos ? fmtInt(Math.round(pos.buyPrice * pos.qty)) : '-'}</td>
                      <td className={`num ${pnlClass(evPct)}`}>{evPct !== undefined ? fmtPct(evPct) : '-'}</td>
                      <td className={`num ${pnlClass(evPnl)}`}>{fmtKrw(evPnl)}</td>
                      <td>{RULE_PAPER_STAGE_KO[x.stage] || x.stage || '-'}</td>
                      <td>{x.position || pos ? '보유' : '-'}</td>
                      <td className="num mono">{x.at && Number.isFinite(x.at) ? fmtKstTime(x.at) : '-'}</td>
                    </ColTr>
                  );
                })}
                {!stRows.length && (
                  <ColTr cols={symCols}>
                    <td colSpan={10} className="muted center">
                      {stRes && !stRes.ok
                        ? stRes.error
                        : pst
                          ? '가상 매매 대상이 없습니다.'
                          : '규칙 가상 매매 상태 파일이 없습니다 (규칙 가상 매매가 꺼져 있거나 아직 실행 전).'}
                    </td>
                  </ColTr>
                )}
              </tbody>
            </table>
          </div>
        </>
      )}

      {sec === 'open' && (
        <div className="table-wrap">
          <ColReset cols={openCols} />
          <table {...colTable(openCols, 'grid')}>
            <ColGroup cols={openCols} />
            <thead>
              <ColTr cols={openCols} head>
                <th>매수 시각<ColGrip cols={openCols} i={0} /></th>
                <th>종목<ColGrip cols={openCols} i={1} /></th>
                <th className="num">매수가<ColGrip cols={openCols} i={2} /></th>
                <th className="num">수량<ColGrip cols={openCols} i={3} /></th>
                <th className="num">총매수액<ColGrip cols={openCols} i={4} /></th>
                <th className="num">현재가<ColGrip cols={openCols} i={5} /></th>
                <th className="num">평가 수익률<ColGrip cols={openCols} i={6} /></th>
                <th className="num">평가 손익<ColGrip cols={openCols} i={7} /></th>
              </ColTr>
            </thead>
            <tbody>
              {open.length > 0 && (() => {
                let cost = 0;
                let krw = 0;
                let n = 0;
                let up = 0;
                let down = 0;
                for (const p of open) {
                  const px = priceOf(p.code);
                  if (!px || px <= 0) continue;
                  const evK = calcPnlKrw(p.buyPrice, px, p.qty, net);
                  cost += p.buyPrice * p.qty;
                  krw += evK;
                  n += 1;
                  if (evK > 0) up += 1;
                  else if (evK < 0) down += 1;
                }
                const pct = cost > 0 ? (krw / cost) * 100 : undefined;
                return (
                  <ColTr cols={openCols} className="row-total">
                    <td>합계</td>
                    <td>{open.length}건 · 이익 {up} / 손실 {down}</td>
                    <td />
                    <td />
                    <td className="num">{cost ? fmtInt(Math.round(cost)) : '-'}</td>
                    <td />
                    <td className={`num ${pnlClass(pct)}`}>{fmtPct(pct)}</td>
                    <td className={`num ${pnlClass(pct)}`}>{n ? fmtKrw(krw) : '-'}</td>
                  </ColTr>
                );
              })()}
              {open.map((p) => {
                const px = priceOf(p.code);
                const evK = px && px > 0 ? calcPnlKrw(p.buyPrice, px, p.qty, net) : undefined;
                const evP = px && px > 0 ? calcPnlPct(p.buyPrice, px, p.qty, net) : undefined;
                return (
                  <ColTr cols={openCols} key={`${p.code}-${p.buyTs}`} onClick={() => go(p.code)} onDoubleClick={() => showCode(p.code)} title={DBL_TIP}>
                    <td className="mono">{fmtKstTime(p.buyTs)}</td>
                    <td>
                      {p.code} {p.name} <NxtTag code={p.code} />
                      {p.paperSource === 'replay' && <span className="code-tag">리플레이</span>}
                    </td>
                    <td className="num">{fmtInt(p.buyPrice)}</td>
                    <td className="num">{fmtInt(p.qty)}주</td>
                    <td className="num">{fmtInt(Math.round(p.buyPrice * p.qty))}</td>
                    <td className="num">{fmtInt(px)}</td>
                    <td className={`num ${pnlClass(evP)}`}>{fmtPct(evP)}</td>
                    <td className={`num ${pnlClass(evK)}`}>{fmtKrw(evK)}</td>
                  </ColTr>
                );
              })}
              {!open.length && (
                <ColTr cols={openCols}>
                  <td colSpan={8} className="muted center">열린 규칙 가상 보유가 없습니다.</td>
                </ColTr>
              )}
            </tbody>
          </table>
        </div>
      )}

      {sec === 'closed' && (
        <div className="table-wrap">
          <ColReset cols={doneCols} />
          <table {...colTable(doneCols, 'grid')}>
            <ColGroup cols={doneCols} />
            <thead>
              <ColTr cols={doneCols} head>
                <th>매수 시각<ColGrip cols={doneCols} i={0} /></th>
                <th>매도 시각<ColGrip cols={doneCols} i={1} /></th>
                <th>종목<ColGrip cols={doneCols} i={2} /></th>
                <th>구분<ColGrip cols={doneCols} i={3} /></th>
                <th className="num">매수가<ColGrip cols={doneCols} i={4} /></th>
                <th className="num">수량<ColGrip cols={doneCols} i={5} /></th>
                <th className="num">총매수액<ColGrip cols={doneCols} i={6} /></th>
                <th className="num">매도가<ColGrip cols={doneCols} i={7} /></th>
                <th className="num">{net ? '순수익률' : '수익률'}<ColGrip cols={doneCols} i={8} /></th>
                <th className="num">{net ? '순손익' : '손익'}<ColGrip cols={doneCols} i={9} /></th>
                <th>청산 사유<ColGrip cols={doneCols} i={10} /></th>
              </ColTr>
            </thead>
            <tbody>
              {closed.length > 0 && (
                <ColTr cols={doneCols} className="row-total">
                  <td>합계</td>
                  <td />
                  <td>{closed.length}건 · 이익 {closedWins} / 손실 {closed.length - closedWins}</td>
                  <td />
                  <td />
                  <td />
                  <td className="num">{closedBuyAmt ? fmtInt(Math.round(closedBuyAmt)) : '-'}</td>
                  <td />
                  <td className={`num ${pnlClass(closedMeanPct)}`}>{fmtPct(closedMeanPct)}</td>
                  <td className={`num ${pnlClass(closedPnl)}`}>{fmtKrw(closedPnl)}</td>
                  <td>{[...byReason].map(([k, n]) => `${k} ${n}`).join(' · ')}</td>
                </ColTr>
              )}
              {closed.map((t, idx) => (
                <ColTr cols={doneCols} key={`${t.code}-${t.ts}-${idx}`} onClick={() => go(t.code)} onDoubleClick={() => showCode(t.code)} title={DBL_TIP}>
                  <td className="mono">{t.buyTs ? fmtKstTime(t.buyTs) : '-'}</td>
                  <td className="mono">{fmtKstTime(t.ts)}</td>
                  <td>{t.code} {t.name} <NxtTag code={t.code} /></td>
                  <td>{t.paperSource === 'replay' ? '리플레이' : '실시간'}</td>
                  <td className="num">{fmtInt(t.buyPrice)}</td>
                  <td className="num">{fmtInt(t.qty)}주</td>
                  <td className="num">{t.buyPrice ? fmtInt(Math.round(t.buyPrice * t.qty)) : '-'}</td>
                  <td className="num">{fmtInt(t.price)}</td>
                  <td className={`num ${pnlClass(t.pnlPct)}`}>{fmtPct(t.pnlPct)}</td>
                  <td className={`num ${pnlClass(t.pnlKrw)}`}>{fmtKrw(t.pnlKrw)}</td>
                  <td className="reason">{t.reason}</td>
                </ColTr>
              ))}
              {!closed.length && (
                <ColTr cols={doneCols}>
                  <td colSpan={11} className="muted center">청산된 규칙 가상 거래가 없습니다.</td>
                </ColTr>
              )}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

function SidePaperBookView({ book, pickBook }: { book: PaperBook; pickBook: (b: PaperViewBook) => void }) {
  const paperSymCols = useColWidths('autoboth.cols.paperSymCols', 13);
  const paperOpenCols = useColWidths('autoboth.cols.paperOpenCols', 12);
  const paperDoneCols = useColWidths('autoboth.cols.paperDoneCols3', 12);
  const snap = useStore((s) => s.snapshot);
  const status = useStore((s) => s.status);
  const openResults = useStore((s) => s.openResults);
  const edgeMode = useStore((s) => s.control.paper);
  const vwapMode = useStore((s) => s.control.vwapMode);
  const vwapLiveRunning = useStore((s) => s.control.vwapLive?.running) === 'true';
  const mode = book === 'vwap' ? vwapMode : edgeMode;
  const quotes = useStore((s) => s.quotes);
  const select = useStore((s) => s.select);
  const setTab = useStore((s) => s.setTab);
  const day = snap?.date || status.date;
  const cursor = snap?.replay?.cursor ?? null;
  const tick = status.live ? snap?.generatedAt : 0;
  // [2026-12-25] (user dual-basis-swing-20261225 step 3) the Edge AI book of a basis: 60틱봉 (edge_only, as before) / 1분봉 (edge_only_1m)
  const [edgeBasis, setEdgeBasisState] = useState<EdgeBasisView>(() => edgeBasisViewOf(localStorage.getItem(EDGE_BASIS_VIEW_KEY)));
  const setEdgeBasis = (b: EdgeBasisView) => {
    localStorage.setItem(EDGE_BASIS_VIEW_KEY, b);
    setEdgeBasisState(b);
  };
  const fetchBook: string = book === 'edge' ? edgeBookOf(edgeBasis) : book;
  const pKey = `paper:${fetchBook}:${day}`;
  const [res, setRes] = useState<PaperRes | null>(() => (day ? peek<PaperRes>(pKey) || null : null));

  useEffect(() => {
    if (!day) return;
    let alive = true;
    const kept = peek<PaperRes>(pKey);
    setRes(kept || null);
    void window.api.getPaper(day, fetchBook).then((r) => {
      if (r.ok) put(pKey, { day, ...r });
      if (alive && (r.ok || !kept)) setRes({ day, ...r });
    });
    return () => {
      alive = false;
    };
  }, [day, tick, status.conn, fetchBook]); // eslint-disable-line react-hooks/exhaustive-deps

  // [2026-11-19] status of the paper-traded symbols (server r022 edge_only_status_<date>.json)
  const sKey = `paperStatus:${fetchBook}:${day}`;
  const [stRes, setStRes] = useState<StatusRes | null>(() => (day ? peek<StatusRes>(sKey) || null : null));
  useEffect(() => {
    if (!day) return;
    let alive = true;
    const kept = peek<StatusRes>(sKey);
    setStRes(kept || null);
    void window.api.getPaperStatus(day, fetchBook).then((r) => {
      if (r.ok) put(sKey, { day, ...r });
      if (alive && (r.ok || !kept)) setStRes({ day, ...r });
    });
    return () => {
      alive = false;
    };
  }, [day, tick, status.conn, fetchBook]); // eslint-disable-line react-hooks/exhaustive-deps
  const pst = cursor === null && stRes && stRes.day === day ? stRes.status : null;
  const statusPrice = useMemo(() => new Map((pst?.symbols || []).map((x) => [x.code, x.price])), [pst]);

  const [grp, setGrp] = useState<'all' | PaperGroup>('all');
  const [savedSec, setSecState] = useState<PaperSec>(() => {
    const v = localStorage.getItem(PAPER_SEC_KEY);
    return v === 'open' || v === 'closed' ? v : 'targets';
  });
  const sec = cursor !== null && savedSec === 'targets' ? 'open' : savedSec;
  const setSec = (v: PaperSec) => {
    setSecState(v);
    try {
      localStorage.setItem(PAPER_SEC_KEY, v);
    } catch {
      /* storage full / off: the choice lasts for this window only */
    }
  };
  // [2026-11-30] "제세금 포함": every figure below follows it
  const net = useStore((s) => s.feesIncluded);
  const setNet = useStore((s) => s.setFeesIncluded);
  const allTrades = useMemo(() => paperTradesFor(paperAsOf(res && res.day === day ? res.trades : [], cursor), net), [res, day, cursor, net]);
  // [2026-12-08] (user 2026-12-08) VWAP book: the Edge AI probability r003 computed on the VWAP signal bar (VWAP trace edge_prob)
  // + the symbols waiting on a VWAP paper limit buy / held now (their 확률 cell shows the Edge AI probability of the signal bar)
  const vwapCodes = useMemo(
    () =>
      book === 'vwap'
        ? [...new Set([...allTrades.map((t) => t.code), ...(pst?.symbols || []).filter((x) => x.position || x.stage === 'limit_wait').map((x) => x.code)])]
        : [],
    [book, allTrades, pst],
  );
  const edgeTrace = useVwapEdgeProbs(day, vwapCodes, tick, 'paper');
  const edgeOn = book === 'vwap' && edgeTrace.day === day;
  const probCut = book === 'vwap' ? (edgeOn ? edgeTrace.thr : undefined) : pst?.threshold;
  const trades = useMemo(() => {
    const base = grp === 'all' ? allTrades : allTrades.filter((t) => t.group === grp);
    if (!edgeOn) return base;
    // the limit entry fills up to VWAP_ENTRY_LIMIT_WAIT_MIN after the signal bar: 15 minutes back
    return base.map((t) => (t.prob !== undefined ? t : { ...t, prob: edgeProbAt(edgeTrace.rows[t.code] || [], t.entryTs, 15 * 60_000) }));
  }, [allTrades, grp, edgeOn, edgeTrace]);
  const groupCount = (g: PaperGroup) => allTrades.filter((t) => t.group === g).length;
  const stRows = useMemo(() => sortStatusRows((pst?.symbols || []).filter((x) => grp === 'all' || x.group === grp)), [pst, grp]);
  // [2026-12-28] (user: 대상 40종목인데 12종목만 보임) the method's other targets below them, with the reason (today only)
  const control = useStore((s) => s.control);
  const unseen = useMemo(
    () =>
      pst && status.live && grp !== 'collector'
        ? unseenTargets(targetsInUse(control.targets?.[book === 'vwap' ? 'vwap' : 'edge'], botRunningOf(control)).list, pst.symbols.map((x) => x.code), snap?.symbols || [], pst.asof)
        : [],
    [pst, status.live, grp, control, book, snap],
  );
  /** [2026-11-20] per code: the open virtual buy, else the last closed one of the day */
  const tradeOf = useMemo(() => {
    const m = new Map<string, { open?: PaperTrade; last?: PaperTrade }>();
    for (const t of allTrades) {
      const e = m.get(t.code) || {};
      if (t.exitTs === undefined) e.open = t;
      else if (!e.last || (t.exitTs || 0) > (e.last.exitTs || 0)) e.last = t;
      m.set(t.code, e);
    }
    return m;
  }, [allTrades]);
  const priceOf = (code: string) => {
    const q = quotes[code];
    if (cursor !== null) return q && q.t <= cursor ? q.price : undefined;
    return q?.price ?? statusPrice.get(code);
  };
  const stale = !!pst && !!status.live && Date.now() - pst.asof > STATUS_STALE_MS;
  const sum = useMemo(() => paperSummary(trades), [trades]);
  // [2026-11-20] per-order budget from the host's settings (once per session)
  const connected = status.conn === 'connected' || status.conn === 'local';
  const orderKrw = usePaperBudget().krw;
  const sumKrw = useMemo(
    () => trades.filter((t) => t.exitTs !== undefined).reduce((a, t) => a + (paperKrw(t.entry, orderKrw, { netPct: t.netPct ?? 0 }) || 0), 0),
    [trades, orderKrw],
  );
  const totals = useMemo(() => paperTotals(trades, orderKrw), [trades, orderKrw]);
  const krwTip = `수익금 = ${fmtInt(orderKrw)}원(1회 매수 상한 MAX_ORDER_AMOUNT_KRW)으로 살 수 있는 주수 기준`;
  const open = trades.filter((t) => t.exitTs === undefined);
  const closed = trades.filter((t) => t.exitTs !== undefined).sort((a, b) => (b.exitTs || 0) - (a.exitTs || 0));
  const go = (code: string) => {
    syncCode(code); // [2026-11-29] the other windows follow in the background (AutoBotHtsH)
    if (snap?.symbols.some((s) => s.code === code)) {
      select(code);
      if (!staysHere()) setTab('timeline');
    }
  };

  const strategy = useStore((s) => s.control.strategy);
  const realEdge = (strategy?.running ?? strategy?.effective) === 'edge';
  const running = mode?.running ?? null;
  // [2026-11-26] Edge AI live orders beside the rule strategy (EDGE_LIVE_ORDERS in the running r003): its trades are real ones, not listed here
  const liveEdge = useStore((s) => s.control.edgeLive?.running === 'true' && s.control.paper?.running === 'paper');
  // a dry-run bot sends no order: not "실제 매매 중" [Codex review]
  const dryRun = useStore((s) => !!s.control.status?.dry_run);
  // [2026-12-07] the VWAP paper book runs beside the real VWAP orders (r029 make_runner): only Edge AI stops its paper buys
  const liveNow = running === 'paper' && !dryRun && book === 'edge' && liveEdge;
  const besideLive = running === 'paper' && !dryRun && book === 'vwap' && vwapLiveRunning;
  const modeText = !mode
    ? '서버가 가상 매매 설정을 모릅니다 (서버 코드 갱신 필요)'
    : running === 'paper'
      ? '실행 중인 봇: 가상 매매 진행 중 (주문 없음)'
      : running === null
        ? `봇이 실행 중이 아닙니다 · 저장된 설정: ${mode.effective === 'paper' ? '켜짐' : '꺼짐'}`
        : '실행 중인 봇: 가상 매매 꺼짐';

  return (
    <div className="paper-view">
      <div className="toolbar">
        <div className="seg" title="가상 매매 장부: Edge AI 매매 / VWAP 매매 / 규칙 매매 (서버에 따로 기록됩니다)">
          {PAPER_VIEW_BOOKS.map((b) => (
            <button key={b} type="button" className={book === b ? 'on' : ''} onClick={() => pickBook(b)}>
              {PAPER_VIEW_BOOK_KO[b]}
            </button>
          ))}
        </div>
        {book === 'edge' && (
          <div className="seg" title="Edge AI 가상 매매 장부의 판정 봉 (켜면 두 기준이 동시에 돌아 장부가 2개입니다)">
            {(['60t', '1m'] as EdgeBasisView[]).map((b) => (
              <button key={b} type="button" className={edgeBasis === b ? 'on' : ''} onClick={() => setEdgeBasis(b)}>
                {EDGE_BASIS_VIEW_KO[b]}
              </button>
            ))}
          </div>
        )}
        {/* [2026-11-28] real orders of this method run: its paper runner only closes - not "가상 매매 진행 중" (user: one of the two) */}
        <span className={`badge-mode ${running === 'paper' && !liveNow ? 'on' : ''}`}>{liveNow ? '실행 중인 봇: 실제 매매 중 (가상 매수 없음, 남은 가상 보유만 청산)' : besideLive ? '실행 중인 봇: 실제 + 가상 매매 진행 중 (가상은 같은 신호 · 주문 없음)' : modeText}</span>
        {/* [2026-11-26] not from a stale status file: after a restart with other settings the old file said "꺼짐" until the new r003 wrote its own */}
        {pst?.logOnly && !stale && (
          <span className="badge-warn" title="서버 r001 EDGE_ONLY_LOG_ONLY - 트리거가 뜬 봉은 edge_only_candidates_<날짜>.jsonl 에 후보로만 기록, 이미 있는 가상 보유는 그대로 청산">
            신규 가상 매수 꺼짐 (후보 기록만)
          </span>
        )}
        {mode?.pending && <span className="badge-warn">⚠ 설정이 바뀌었습니다 → r003 재시작 후 적용</span>}
        {book === 'vwap' && vwapLiveRunning && <span className="badge-warn">실제 주문 내역은 매매 결과 탭에 있습니다</span>}
        {book === 'edge' && realEdge && <span className="badge-warn">매매 방식이 Edge AI(실제 주문)입니다 - 가상 매매는 돌지 않고, 실제 내역은 매매 결과 탭에 있습니다</span>}
        {book === 'edge' && liveEdge && !realEdge && <span className="badge-warn">Edge AI 실제 매매 중 - 실제 주문 내역은 이 창이 아니라 매매 결과 탭에 있습니다</span>}
        <button type="button" className="chip link" title={`${PAPER_VIEW_BOOK_KO[book]}의 실제 주문 내역: 매매 결과 탭을 이 매매 방식으로 걸러 엽니다`} onClick={() => openResults(book, 'live')}>
          실제 매매 결과 →
        </button>
        <span className="muted">Edge AI 확률만으로 판단한 가상 매수/매도 기록입니다. 실제 주문·계좌와 무관합니다. 켜고 끄기는 제어 탭.</span>
      </div>
      <div className="toolbar">
        <div className="seg">
          {(['all', 'watch', 'collector'] as const).map((g) => (
            <button
              key={g}
              className={grp === g ? 'on' : ''}
              onClick={() => setGrp(g)}
              title={g === 'collector' ? '틱 수집기가 모으는 감시목록 밖 종목 - 틱 파일 1분봉으로 판단, 상한은 감시 종목과 별도' : undefined}
            >
              {g === 'all' ? `전체 (${allTrades.length})` : `${PAPER_GROUP_KO[g]} (${groupCount(g)})`}
            </button>
          ))}
        </div>
        <label className="check" title={`켜면 손익에서 추정 비용을 뺍니다 (${feeLabel()}) - 보유 중은 지금 판다고 본 비용. 보유 현황 / 매매 결과와 같은 설정`}>
          <input type="checkbox" checked={net} onChange={(e) => setNet(e.target.checked)} /> 제세금 포함
        </label>
      </div>
      <div className="kpis">
        <div className="kpi">
          <span>청산 / 보유</span>
          <b>
            {sum.closed} / {sum.open}
          </b>
        </div>
        <div className="kpi" title="하루 가상 매수 횟수 상한 (r001 EDGE_ONLY_MAX_ENTRIES_PER_DAY / EDGE_ONLY_COLLECTOR_MAX_ENTRIES_PER_DAY) - 상한에 닿으면 그날은 더 사지 않음">
          <span>오늘 매수 / 상한</span>
          <b className="small">
            {pst
              ? (['watch', 'collector'] as const)
                  .filter((g) => grp === 'all' || grp === g)
                  .map((g) => {
                    const gs = pst.groups[g];
                    const full = gs.enabled && gs.entries >= gs.maxEntries;
                    return (
                      <span key={g} className={full ? 'warn-text' : undefined}>
                        {g === 'collector' && grp === 'all' ? ' · ' : ''}
                        {PAPER_GROUP_KO[g]} {gs.enabled ? `${gs.entries}/${gs.maxEntries}회${full ? ' (상한)' : ''}` : '꺼짐'}
                      </span>
                    );
                  })
              : '-'}
          </b>
        </div>
        <div className="kpi">
          <span>승률</span>
          <b>{sum.closed ? `${(sum.winRate * 100).toFixed(0)}% (${sum.wins}/${sum.closed})` : '-'}</b>
        </div>
        <div className="kpi">
          <span>{net ? '순손익 합계 (제세금 포함)' : '손익 합계 (비용 차감 전)'}</span>
          <b
            className={pnlClass(sum.closed ? sumKrw : undefined)}
            title={`평균 % = 순손익 합계 금액 / 총매수액 (거래당 단순 평균 ${sum.closed ? fmtPct(sum.meanPct) : '-'}) · ${krwTip}`}
          >
            {sum.closed ? `${totals.buy > 0 ? fmtPct((sumKrw / totals.buy) * 100) : fmtPct(sum.meanPct)} · ${fmtKrw(sumKrw)}` : '-'}
          </b>
          {sum.closed > 0 && (
            <small className="nowrap" title={`청산된 거래의 금액 (${krwTip}) · 매도액은 수수료·세금 전 - 순손익 = 매도 - 매수 - 비용`}>
              매수 {fmtInt(Math.round(totals.buy))}원 · 매도 {fmtInt(Math.round(totals.sell))}원
            </small>
          )}
        </div>
        <div className="kpi">
          <span>청산 사유</span>
          <b className="small">
            {Object.entries(sum.byReason)
              .map(([k, n]) => `${PAPER_EXIT_KO[k] || k} ${n}`)
              .join(' · ') || '-'}
          </b>
        </div>
      </div>
      {cursor !== null && <p className="muted">{fmtKstTime(cursor)} 기준 가상 보유 및 청산 내역</p>}
      {res && !res.ok && <p className="err">{res.error}</p>}

      <div className="toolbar paper-sec">
        <div className="seg" role="tablist" aria-label="가상 매매 구역">
          {(
            [
              ['targets', `가상 매매 대상 (${stRows.length + unseen.length})`],
              ['open', `가상 보유 (${open.length})`],
              ['closed', `청산 내역 (${closed.length})`],
            ] as const
          ).filter(([k]) => cursor === null || k !== 'targets').map(([k, label]) => (
            <button key={k} type="button" role="tab" aria-selected={sec === k} className={sec === k ? 'on' : ''} onClick={() => setSec(k)}>
              {label}
            </button>
          ))}
        </div>
      </div>

      {sec === 'targets' && (
        <>
      <h4>
        가상 매매 대상 ({stRows.length + unseen.length})
        {unseen.length > 0 && <span className="muted small"> · 지금 판정 중 {stRows.length}</span>}
        {pst && <span className="muted small"> · {fmtKstTime(pst.asof)} 기준{stale ? ' (오래됨 - 봇이 멈췄거나 정규장 밖)' : ''}</span>}
      </h4>
      {pst ? (
        <div className="toolbar small">
          {(['watch', 'collector'] as const)
            .filter((g) => grp === 'all' || grp === g)
            .map((g) => {
              const gs = pst.groups[g];
              return (
                <span key={g} className="muted">
                  {PAPER_GROUP_KO[g]}:{' '}
                  {gs.enabled ? `보유 ${gs.open}/${gs.maxPositions} · 오늘 매수 ${gs.entries}/${gs.maxEntries}` : '꺼짐'}
                </span>
              );
            })}
          <span className="muted">
            {paperExploring(pst)
              ? `확률 기준 ${pst.threshold!.toFixed(3)} (탐색: 상위 ${pst.exploreTopPct}% - 모델 기준 없음, 가상 매매만)`
              : `확률 기준 ${edgeCutText(pst.threshold)}`}
            {splitRuleText(pst.splitExit)
              ? ` · ${splitRuleText(pst.splitExit)}` // [2026-12-31]
              : trailRuleText(pst.trail)
              ? ` · ${trailRuleText(pst.trail)}${pst.timeExit === false || pst.label?.horizon === undefined ? '' : ` / ${pst.label.horizon}분`}` // [2026-12-12]
              : pst.label?.tp !== undefined ? ` · 목표 +${pst.label.tp}% / 손절 -${pst.label.sl}% / ${pst.timeExit === false ? '시간 청산 꺼짐' : `${pst.label.horizon}분`}` : ''}
            {!pst.splitExit && !pst.trail && exitDiffers(pst) ? ` (직접 설정 - 모델 +${pst.modelLabel!.tp}% / -${pst.modelLabel!.sl}% / ${pst.modelLabel!.horizon}분)` : ''}
            {pst.entryWindow ? ` · 매수 ${pst.entryWindow[0]}~${pst.entryWindow[1]}` : ''}
            {pst.nxt && pst.nxtSessions?.nxt_pre ? ` · NXT 장전 ${pst.nxtSessions.nxt_pre.entryWindow.join('~')}` : ''}
            {pst.nxt && pst.nxtSessions?.nxt_after ? ` · NXT 장후 ${pst.nxtSessions.nxt_after.entryWindow.join('~')}` : ''}
            {pst.modelId ? ` · 모델 ${pst.modelId}` : ''}
          </span>
        </div>
      ) : null}
      <div className="table-wrap">
        <ColReset cols={paperSymCols} />
        <table {...colTable(paperSymCols, 'grid')}>
          <ColGroup cols={paperSymCols} />
          <thead>
            <ColTr cols={paperSymCols} head>
              <th>종목<ColGrip cols={paperSymCols} i={0} /></th>
              <th>구분<ColGrip cols={paperSymCols} i={1} /></th>
              <th className="num">현재가<ColGrip cols={paperSymCols} i={2} /></th>
              <th className="num" title="가상 보유 중이면 그 매수가, 오늘 청산했으면 마지막 거래의 매수가">매수가<ColGrip cols={paperSymCols} i={3} /></th>
              <th className="num" title={krwTip}>수량<ColGrip cols={paperSymCols} i={4} /></th>
              <th className="num" title={krwTip}>총매수액<ColGrip cols={paperSymCols} i={5} /></th>
              <th className="num" title={`가상 보유 중 = 현재가 기준 평가 수익률, 청산 = 마지막 거래의 수익률 - ${net ? '수수료·세금 뺌' : '비용 차감 전'}`}>수익률<ColGrip cols={paperSymCols} i={6} /></th>
              <th className="num" title={krwTip}>수익금<ColGrip cols={paperSymCols} i={7} /></th>
              <th className="num">마지막 봉<ColGrip cols={paperSymCols} i={8} /></th>
              <th className="num">봉 수<ColGrip cols={paperSymCols} i={9} /></th>
              <th>마지막 판단<ColGrip cols={paperSymCols} i={10} /></th>
              <th className="num">확률<ColGrip cols={paperSymCols} i={11} /></th>
              <th className="num">확인 시각<ColGrip cols={paperSymCols} i={12} /></th>
            </ColTr>
          </thead>
          <tbody>
            {stRows.length > 0 &&
              (() => {
                // [2026-12-07] (user 2026-12-07) the sum on top. [2026-12-09] (user 2026-12-09: 청산 내역 -48,857원 인데 여기는 +28,554원)
                // it summed only the rows below - a closed symbol by its LAST trade, and none of the symbols that left today's list
                // (9 of 19 closed symbols, 9 of 22 trades on 12-09). Now the day's whole result, the two other tabs' sums together:
                // every closed trade (= 청산 내역 합계) + every open position at the current price (= 가상 보유 합계)
                let cost = 0;
                let krw = 0;
                let win = 0;
                let lose = 0;
                let closedKrw = 0;
                let openKrw = 0;
                let openN = 0;
                for (const t of closed) {
                  const q = paperQty(t.entry, orderKrw);
                  if (t.netPct !== undefined) {
                    if (t.netPct > 0) win += 1;
                    else if (t.netPct < 0) lose += 1;
                  }
                  if (!q || !t.entry) continue;
                  const v = paperKrw(t.entry, orderKrw, { netPct: t.netPct ?? 0 }) ?? 0;
                  cost += q * t.entry;
                  krw += v;
                  closedKrw += v;
                }
                for (const t of open) {
                  const q = paperQty(t.entry, orderKrw);
                  const ev = paperEval(t.entry, paperOpenPx(t, priceOf(t.code)), orderKrw, net);
                  if (!q || !ev) continue;
                  cost += q * t.entry;
                  krw += ev.krw;
                  openKrw += ev.krw;
                  openN += 1;
                  if (ev.krw > 0) win += 1;
                  else if (ev.krw < 0) lose += 1;
                }
                const pct = cost > 0 ? (krw / cost) * 100 : undefined;
                return (
                  <ColTr cols={paperSymCols}
                    className="row-total"
                    title={`오늘 전체 (${net ? '수수료·세금 뺌' : '비용 차감 전'}) = 청산 ${closed.length}건 ${fmtKrw(closedKrw)} (청산 내역 합계) + 보유 ${openN}건 평가 ${fmtKrw(openKrw)} (가상 보유 합계). 아래 줄은 종목별 지금 상태(청산 종목은 마지막 거래)라 더해도 이 값과 다를 수 있습니다`}
                  >
                    <td>
                      오늘 전체 · 청산 {closed.length}건 · 보유 {open.length}
                    </td>
                    <td />
                    <td />
                    <td />
                    <td />
                    <td className="num">{cost ? fmtInt(cost) : '-'}</td>
                    <td className={`num ${pnlClass(pct)}`}>{fmtPct(pct)}</td>
                    <td className={`num ${pnlClass(pct)}`}>{cost ? fmtKrw(krw) : '-'}</td>
                    <td />
                    <td />
                    <td>
                      이익 {win} / 손실 {lose}
                    </td>
                    <td />
                    <td />
                  </ColTr>
                );
              })()}
            {stRows.map((x) => {
              const tr = tradeOf.get(x.code);
              const price = quotes[x.code]?.price ?? x.price;
              const buy = x.position?.entry ?? tr?.open?.entry ?? tr?.last?.entry;
              const held = !!(x.position || tr?.open);
              const ev = held ? paperEval(buy, paperOpenPx(tr?.open, price), orderKrw, net) : null;   // [2026-12-12 Codex] a half sold
              const pct = held ? ev?.pct : tr?.last?.netPct;
              return (
              <ColTr cols={paperSymCols} key={x.code} onClick={() => go(x.code)} onDoubleClick={() => showCode(x.code)} title={DBL_TIP} className={x.position ? 'row-held' : undefined}>
                <td>
                  {x.code} {x.name} <NxtTag code={x.code} />
                </td>
                <td>{PAPER_GROUP_KO[x.group]}</td>
                <td className="num">{fmtInt(x.price)}</td>
                <td className="num">{buy ? fmtInt(buy) : '-'}</td>
                {BuySize({ entry: buy, budget: orderKrw })}
                <td className={`num ${pnlClass(pct)}`} title={held ? '가상 보유 - 현재가 기준 평가' : tr?.last ? '오늘 청산한 마지막 거래의 순수익률' : ''}>
                  {pct !== undefined ? `${fmtPct(pct)}${held ? '' : ' 청산'}` : '-'}
                </td>
                <td className={`num ${pnlClass(pct)}`} title={krwTip}>
                  {fmtKrw(held ? ev?.krw : tr?.last ? paperKrw(buy, orderKrw, { netPct: tr.last.netPct ?? 0 }) : undefined)}
                </td>
                <td className="num mono">{x.bar || '-'}</td>
                <td className="num">{x.bars || '-'}</td>
                <td>{x.position ? '가상 보유 중' : paperStageText(x.stage)}</td>
                {(() => {
                  // [2026-12-08] (user 2026-12-08) VWAP book: no probability of its own - the Edge AI one of the symbol's last
                  // VWAP signal bar (limit wait / held), marked "E"
                  const rows = book === 'vwap' && x.prob === undefined && (x.position || x.stage === 'limit_wait') && edgeOn ? edgeTrace.rows[x.code] : undefined;
                  const ep = rows?.length ? rows[rows.length - 1].prob : undefined;
                  const p = x.prob ?? ep;
                  const cut = x.prob !== undefined ? pst?.threshold : probCut;
                  return (
                    <td
                      className={`num ${p !== undefined && cut !== undefined && p >= cut ? 'prob-ok' : ''}`}
                      title={ep !== undefined ? 'VWAP 신호 봉에서 r003 이 계산한 Edge AI 확률 (기록만 - 매수 판단에는 쓰지 않음)' : undefined}
                    >
                      {p !== undefined ? p.toFixed(3) : '-'}
                      {ep !== undefined ? <span className="muted small"> E</span> : null}
                    </td>
                  );
                })()}
                <td className="num mono">{x.at ? fmtKstTime(x.at) : '-'}</td>
              </ColTr>
              );
            })}
            {unseen.map((x) => {
              const last = tradeOf.get(x.code)?.last;
              const pct = last?.netPct;
              return (
                <ColTr cols={paperSymCols} key={x.code} onClick={() => go(x.code)} onDoubleClick={() => showCode(x.code)} title={DBL_TIP}>
                  <td className="muted">
                    {x.code} {x.name} <NxtTag code={x.code} />
                  </td>
                  <td className="muted">{PAPER_GROUP_KO.watch}</td>
                  <td className="num muted">{quotes[x.code] ? fmtInt(quotes[x.code].price) : '-'}</td>
                  <td className="num">{last?.entry ? fmtInt(last.entry) : '-'}</td>
                  {BuySize({ entry: last?.entry, budget: orderKrw })}
                  <td className={`num ${pnlClass(pct)}`}>{pct !== undefined ? `${fmtPct(pct)} 청산` : '-'}</td>
                  <td className={`num ${pnlClass(pct)}`} title={krwTip}>
                    {fmtKrw(last ? paperKrw(last.entry, orderKrw, { netPct: last.netPct ?? 0 }) : undefined)}
                  </td>
                  <td className="num">-</td>
                  <td className="num">-</td>
                  <td className="muted">{x.why}</td>
                  <td className="num">-</td>
                  <td className="num">-</td>
                </ColTr>
              );
            })}
            {!stRows.length && !unseen.length && (
              <ColTr cols={paperSymCols}>
                <td colSpan={13} className="muted center">
                  {stRes && !stRes.ok
                    ? stRes.error
                    : pst
                      ? '이 구분의 가상 매매 대상이 없습니다.'
                      : '가상 매매 상태 파일이 없습니다 (가상 매매가 꺼져 있거나, 봇이 정규장에 돌지 않았거나, 서버 코드 갱신 전).'}
                </td>
              </ColTr>
            )}
          </tbody>
        </table>
      </div>
        </>
      )}

      {sec === 'open' && (
        <>
      {(() => {
        // [2026-12-08] (user 2026-12-08) the held paper positions by buy probability band, at the current price
        const evOf = (t: PaperTrade) => paperEval(t.entry, paperOpenPx(t, priceOf(t.code)), orderKrw, net);
        return (
          <ProbBandTable
            bands={probBuckets(open, 0.02, (t) => evOf(t)?.pct)}
            cut={probCut}
            edgeNote={book === 'vwap'}
            krwOf={(t) => (paperQty(t.entry, orderKrw) ? evOf(t)?.krw : undefined)}
            labels={{ wins: '이익 중 / 손실 중', winRate: '이익 비율', mean: '평균 평가 수익률', krw: '평가 손익' }}
            krwTip={krwTip}
          />
        );
      })()}
      <div className="table-wrap">
        <ColReset cols={paperOpenCols} />
        <table {...colTable(paperOpenCols, 'grid')}>
          <ColGroup cols={paperOpenCols} />
          <thead>
            <ColTr cols={paperOpenCols} head>
              <th>매수 시각<ColGrip cols={paperOpenCols} i={0} /></th>
              <th>종목<ColGrip cols={paperOpenCols} i={1} /></th>
              <th className="num">매수가<ColGrip cols={paperOpenCols} i={2} /></th>
              <th className="num" title={krwTip}>수량<ColGrip cols={paperOpenCols} i={3} /></th>
              <th className="num" title={krwTip}>총매수액<ColGrip cols={paperOpenCols} i={4} /></th>
              <th className="num">확률<ColGrip cols={paperOpenCols} i={5} /></th>
              <th className="num">현재가<ColGrip cols={paperOpenCols} i={6} /></th>
              <th className="num">평가 수익률<ColGrip cols={paperOpenCols} i={7} /></th>
              <th className="num" title={krwTip}>평가 손익<ColGrip cols={paperOpenCols} i={8} /></th>
              <th className="num">목표가<ColGrip cols={paperOpenCols} i={9} /></th>
              <th className="num">손절가<ColGrip cols={paperOpenCols} i={10} /></th>
              <th>트리거<ColGrip cols={paperOpenCols} i={11} /></th>
            </ColTr>
          </thead>
          <tbody>
            {open.length > 0 &&
              (() => {
                // [2026-12-07] (user 2026-12-07) the sum of the open paper positions on top: bought amount, evaluated P/L and its rate
                // over the bought amount (the same per-row figures below; rows without a quantity or a price are left out)
                let cost = 0;
                let krw = 0;
                let n = 0;
                let up = 0;
                let down = 0;
                for (const t of open) {
                  const q = paperQty(t.entry, orderKrw);
                  const ev = paperEval(t.entry, paperOpenPx(t, priceOf(t.code)), orderKrw, net);
                  if (!q || !ev) continue;
                  cost += q * t.entry;
                  krw += ev.krw;
                  n += 1;
                  if (ev.krw > 0) up += 1;
                  else if (ev.krw < 0) down += 1;
                }
                const pct = cost > 0 ? (krw / cost) * 100 : undefined;
                return (
                  <ColTr cols={paperOpenCols} className="row-total" title={`가상 보유 합계 - 수량과 현재가가 있는 ${n}건 (${net ? '수수료·세금 뺌' : '비용 차감 전'}), 수익률 = 평가 손익 합 / 총매수액 합`}>
                    <td>합계</td>
                    <td>
                      {n}건 · 이익 {up} / 손실 {down}
                    </td>
                    <td />
                    <td />
                    <td className="num">{cost ? fmtInt(cost) : '-'}</td>
                    <td />
                    <td />
                    <td className={`num ${pnlClass(pct)}`}>{fmtPct(pct)}</td>
                    <td className={`num ${pnlClass(pct)}`}>{n ? fmtKrw(krw) : '-'}</td>
                    <td />
                    <td />
                    <td />
                  </ColTr>
                );
              })()}
            {open.map((t) => {
              const price = priceOf(t.code);
              const ev = paperEval(t.entry, paperOpenPx(t, price), orderKrw, net);   // [2026-12-12 Codex] a half sold before
              const pct = ev?.pct;
              return (
                <ColTr cols={paperOpenCols} key={`${t.code}-${t.entryTs}`} onClick={() => go(t.code)} onDoubleClick={() => showCode(t.code)} title={DBL_TIP}>
                  <td className="mono">{fmtKstTime(t.entryTs)}</td>
                  <td>
                    {t.code} {t.name} <NxtTag code={t.code} />
                    {t.group === 'collector' && <span className="code-tag">수집기</span>}
                    {t.session !== 'regular' && <span className="code-tag">{PAPER_SESSION_KO[t.session]}</span>}
                    {t.partial && (
                      <span className="code-tag" title={`분할 매도: ${Math.round(t.partial.frac * 100)}%를 ${fmtInt(t.partial.px)}원에 먼저 팔았습니다. 평가 수익률·손익은 그 매도와 남은 수량의 현재가를 합친 값입니다.`}>
                        {Math.round(t.partial.frac * 100)}% 매도 {fmtInt(t.partial.px)}
                      </span>
                    )}
                  </td>
                  <td className="num">{fmtInt(t.entry)}</td>
                  {BuySize({ entry: t.entry, budget: orderKrw })}
                  <td className="num" title={t.explore ? '탐색 매수: 모델 기준이 없어 확률 상위 N% 기준으로 가상 매수' : undefined}>{t.prob !== undefined ? t.prob.toFixed(3) : '-'}{t.explore ? ' *' : ''}</td>
                  <td className="num">{fmtInt(price)}</td>
                  <td className={`num ${pnlClass(pct)}`}>{fmtPct(pct)}</td>
                  <td className={`num ${pnlClass(pct)}`}>{fmtKrw(ev?.krw)}</td>
                  <td className="num" title={t.trailing ? '트레일링: 이 가격부터 고점을 따라갑니다 (이 가격에 팔지 않음)' : undefined}>
                    {fmtInt(t.tpPx)}
                    {t.trailing ? ' 추적' : ''}
                  </td>
                  <td className="num">{fmtInt(t.slPx)}</td>
                  <td className="reason">{t.trigger}</td>
                </ColTr>
              );
            })}
            {!open.length && (
              <ColTr cols={paperOpenCols}>
                <td colSpan={12} className="muted center">
                  가상 보유가 없습니다.
                </td>
              </ColTr>
            )}
          </tbody>
        </table>
      </div>
        </>
      )}

      {sec === 'closed' && (
        <>
      <h4>
        청산 내역 ({closed.length})
        {(() => {
          // [2026-12-08] (user) the day's closed KRW sum beside the title too, visible without scrolling the table
          let k = 0;
          let n = 0;
          for (const t of closed) {
            const v = paperKrw(t.entry, orderKrw, { netPct: t.netPct ?? 0 });
            if (v !== undefined && paperQty(t.entry, orderKrw)) (k += v), (n += 1);
          }
          return n ? (
            <span className={`h4-sum ${pnlClass(k)}`} title={`청산 ${n}건의 ${net ? '순손익 (수수료·세금 뺌)' : '손익 (비용 차감 전)'} 합계`}>
              {' '}
              · {net ? '순손익' : '손익'} {fmtKrw(k)}
            </span>
          ) : null;
        })()}
      </h4>
      <ProbBandTable
        bands={probBuckets(closed)}
        cut={probCut}
        edgeNote={book === 'vwap'}
        krwOf={(t) => (paperQty(t.entry, orderKrw) ? paperKrw(t.entry, orderKrw, { netPct: t.netPct ?? 0 }) : undefined)}
        labels={{ wins: '이익 / 손실', winRate: '승률', mean: `평균 ${net ? '순수익률' : '수익률'}`, krw: net ? '순손익' : '손익' }}
        krwTip={krwTip}
      />
      <div className="table-wrap">
        <ColReset cols={paperDoneCols} />
        <table {...colTable(paperDoneCols, 'grid')}>
          <ColGroup cols={paperDoneCols} />
          <thead>
            <ColTr cols={paperDoneCols} head>
              <th>매수 시각<ColGrip cols={paperDoneCols} i={0} /></th>
              <th>매도 시각<ColGrip cols={paperDoneCols} i={1} /></th>
              <th>종목<ColGrip cols={paperDoneCols} i={2} /></th>
              <th className="num" title={'매수할 때 Edge AI 모델이 낸 확률 (* = 탐색 매수: 모델 기준이 없어 확률 상위 N% 로 가상 매수)'}>매수 확률<ColGrip cols={paperDoneCols} i={3} /></th>
              <th className="num">매수가<ColGrip cols={paperDoneCols} i={4} /></th>
              <th className="num" title={krwTip}>수량<ColGrip cols={paperDoneCols} i={5} /></th>
              <th className="num" title={krwTip}>총매수액<ColGrip cols={paperDoneCols} i={6} /></th>
              <th className="num">매도가<ColGrip cols={paperDoneCols} i={7} /></th>
              <th className="num">{net ? '순수익률' : '수익률'}<ColGrip cols={paperDoneCols} i={8} /></th>
              <th className="num" title={krwTip}>{net ? '순손익' : '손익'}<ColGrip cols={paperDoneCols} i={9} /></th>
              <th>청산 사유<ColGrip cols={paperDoneCols} i={10} /></th>
              <th className="num">보유(분)<ColGrip cols={paperDoneCols} i={11} /></th>
            </ColTr>
          </thead>
          <tbody>
            {closed.length > 0 &&
              (() => {
                // [2026-12-07] (user 2026-12-07) the sum of the day's closed paper trades on top: count with winners / losers, exits by
                // reason, bought amount, the rate over the bought amount and the KRW sum (the per-row figures below; rows without a
                // quantity count in the reasons / mean rate but not in the KRW figures)
                let cost = 0;
                let krw = 0;
                let win = 0;
                let lose = 0;
                let held = 0;
                let heldN = 0;
                let pctSum = 0;
                let pctN = 0;
                let pnlN = 0;
                let probSum = 0;
                let probN = 0;
                const why = new Map<string, number>();
                for (const t of closed) {
                  if (t.prob !== undefined) (probSum += t.prob), (probN += 1);
                  const r = PAPER_EXIT_KO[t.reason || ''] || t.reason || '-';
                  why.set(r, (why.get(r) || 0) + 1);
                  if (t.netPct !== undefined) {
                    pctSum += t.netPct;
                    pctN += 1;
                    if (t.netPct > 0) win += 1;
                    else if (t.netPct < 0) lose += 1;
                  }
                  if (t.heldMin !== undefined) {
                    held += t.heldMin;
                    heldN += 1;
                  }
                  const q = paperQty(t.entry, orderKrw);
                  if (q && t.entry) {
                    pnlN += 1;
                    cost += q * t.entry;
                    krw += paperKrw(t.entry, orderKrw, { netPct: t.netPct ?? 0 }) ?? 0;
                  }
                }
                const pct = cost > 0 ? (krw / cost) * 100 : undefined;
                const mean = pctN ? pctSum / pctN : undefined;
                return (
                  <ColTr cols={paperDoneCols}
                    className="row-total"
                    title={`청산 합계 (${net ? '수수료·세금 뺌' : '비용 차감 전'}) - 수익률 = 순손익 합 / 총매수액 합, 거래당 평균 ${fmtPct(mean)}`}
                  >
                    <td>합계</td>
                    <td />
                    <td>
                      {closed.length}건 · 이익 {win} / 손실 {lose}
                    </td>
                    <td className="num muted" title="매수 확률 평균">
                      {probN ? `평균 ${(probSum / probN).toFixed(3)}` : '-'}
                    </td>
                    <td />
                    <td />
                    <td className="num">{cost ? fmtInt(cost) : '-'}</td>
                    <td />
                    <td className={`num ${pnlClass(pct)}`} title={`거래당 평균 ${fmtPct(mean)}`}>{fmtPct(pct)}</td>
                    <td className={`num ${pnlClass(krw)}`} title={`손익 합계 - 수량이 0 인 거래(1주 값이 1회 금액보다 큼) ${closed.length - pnlN}건 제외`}>
                      {cost ? fmtKrw(krw) : '-'}
                    </td>
                    <td>{[...why].map(([k, v]) => `${k} ${v}`).join(' · ')}</td>
                    <td className="num">{heldN ? Math.round(held / heldN) : '-'}</td>
                  </ColTr>
                );
              })()}
            {closed.map((t) => (
              <ColTr cols={paperDoneCols} key={`${t.code}-${t.entryTs}`} onClick={() => go(t.code)} onDoubleClick={() => showCode(t.code)} title={DBL_TIP}>
                <td className="mono">{fmtKstTime(t.entryTs)}</td>
                <td className="mono">{fmtKstTime(t.exitTs)}</td>
                <td>
                  {t.code} {t.name} <NxtTag code={t.code} />
                  {t.group === 'collector' && <span className="code-tag">수집기</span>}
                    {t.session !== 'regular' && <span className="code-tag">{PAPER_SESSION_KO[t.session]}</span>}
                </td>
                <td className="num" title={t.explore ? '탐색 매수: 모델 기준이 없어 확률 상위 N% 기준으로 가상 매수' : '매수할 때 Edge AI 모델이 낸 확률'}>
                  {t.prob !== undefined ? t.prob.toFixed(3) : '-'}
                  {t.explore ? ' *' : ''}
                </td>
                <td className="num">{fmtInt(t.entry)}</td>
                {BuySize({ entry: t.entry, budget: orderKrw })}
                <td className="num">{fmtInt(t.exit)}</td>
                <td className={`num ${pnlClass(t.netPct)}`}>{fmtPct(t.netPct)}</td>
                <td className={`num ${pnlClass(t.netPct)}`}>{fmtKrw(paperKrw(t.entry, orderKrw, { netPct: t.netPct ?? 0 }))}</td>
                <td>
                  {PAPER_EXIT_KO[t.reason || ''] || t.reason}
                  {t.partial && (
                    <span className="muted small" title={`먼저 ${Math.round(t.partial.frac * 100)}%를 ${fmtInt(t.partial.px)}에 매도 - 매도가 / 수익률은 두 번 매도의 평균`}>
                      {' '}
                      ({Math.round(t.partial.frac * 100)}% {fmtInt(t.partial.px)} 선매도)
                    </span>
                  )}
                  {t.estimated && (
                    <span className="muted small" title="마감 시각에 새 체결가가 없어 마지막으로 본 가격으로 계산했습니다">
                      {' '}
                      (추정)
                    </span>
                  )}
                </td>
                <td className="num">{t.heldMin !== undefined ? Math.round(t.heldMin) : '-'}</td>
              </ColTr>
            ))}
            {!closed.length && (
              <ColTr cols={paperDoneCols}>
                <td colSpan={12} className="muted center">
                  {trades.length ? '아직 청산된 가상 거래가 없습니다.' : '이 날짜의 가상 매매 기록이 없습니다 (가상 매매가 꺼져 있었거나 매수 신호가 없었음).'}
                </td>
              </ColTr>
            )}
          </tbody>
        </table>
      </div>
        </>
      )}
    </div>
  );
}

/** [2026-11-25] the exits in use differ from the model's label (set in the control tab: EDGE_ONLY_TP_PCT / SL_PCT / HORIZON_MIN) */
function exitDiffers(pst: PaperStatus): boolean {
  const a = pst.label;
  const m = pst.modelLabel;
  if (!a || !m || m.tp === undefined) return false;
  return a.tp !== m.tp || a.sl !== m.sl || a.horizon !== m.horizon;
}

/** [2026-12-08] (user 2026-12-08) trades grouped by buy probability band (shared/paper.ts probBuckets): count, winners / losers, the
 *  winners' share, mean rate and the KRW sum (trades without a quantity left out of the KRW sum); the band holding the cut is marked */
export function ProbBandTable<T = PaperTrade>(props: {
  bands: ProbBucket<T>[];
  cut: number | undefined;
  krwOf: (t: T) => number | undefined;
  labels: { wins: string; winRate: string; mean: string; krw: string };
  krwTip: string;
  /** VWAP book: the probabilities are the Edge AI ones just before the buy */
  edgeNote?: boolean;
}) {
  const { bands, cut, krwOf, labels } = props;
  if (!bands.length) return null;
  return (
    <div className="table-wrap short prob-bands-wrap">
      <table className="grid compact prob-bands">
        <thead>
          <tr>
            <th
              title={
                props.edgeNote
                  ? 'VWAP 매수에는 자체 확률이 없어, VWAP 매수 신호가 난 1분봉에서 Edge AI 모델이 계산한 확률을 씁니다 (기록만 - 매수 판단에는 쓰지 않음, 2026-12-08 r003 재시작 이후 매수부터, 아래 끝 포함)'
                  : '매수할 때 Edge AI 모델이 낸 확률 구간 (아래 끝 포함)'
              }
            >
              {props.edgeNote ? 'Edge AI 확률 구간 (VWAP 신호 봉)' : '매수 확률 구간'}
            </th>
            <th className="num">건수</th>
            <th className="num">{labels.wins}</th>
            <th className="num" title="수익률 > 0 인 거래의 비율">{labels.winRate}</th>
            <th className="num">{labels.mean}</th>
            <th className="num" title={props.krwTip}>{labels.krw}</th>
          </tr>
        </thead>
        <tbody>
          {bands.map((b) => {
            let krw = 0;
            let any = false;
            for (const t of b.trades) {
              const v = krwOf(t);
              if (v !== undefined) (krw += v), (any = true);
            }
            return (
              <tr key={b.lo} className="nohover" title={cut !== undefined && b.lo >= cut ? `현재 매수 기준 ${cut.toFixed(3)} 이상 구간` : undefined}>
                <td className="mono">
                  {b.lo.toFixed(2)} ~ {b.hi.toFixed(2)}
                  {cut !== undefined && cut > b.lo && cut < b.hi ? <span className="muted small"> (기준 {cut.toFixed(3)})</span> : null}
                </td>
                <td className="num">{b.n}</td>
                <td className="num">
                  {b.wins} / {b.n - b.wins}
                </td>
                <td className={`num ${b.winRate >= 50 ? 'gain' : ''}`}>{b.winRate.toFixed(0)}%</td>
                <td className={`num ${pnlClass(b.meanPct)}`}>{fmtPct(b.meanPct)}</td>
                <td className={`num ${pnlClass(krw)}`}>{any ? fmtKrw(krw) : '-'}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

/** [2026-12-08] (user 2026-12-08: VWAP 매매 탭에도 매수 확률 구간별) per symbol, oldest first, the Edge AI probabilities r003 wrote on
 *  the VWAP signal bars of `mode` (strategy_eval_vwap edge_prob, r022 score_now) + the Edge cut of the last one; refreshed with tick */
export function useVwapEdgeProbs(day: string, codes: string[], tick: unknown, mode: 'paper' | 'live') {
  const [st, setSt] = useState<{ day: string; rows: Record<string, { ts: number; prob: number }[]>; thr?: number }>({ day: '', rows: {} });
  const key = [...codes].sort().join(',');
  useEffect(() => {
    if (!key || !day) return;
    let alive = true;
    void (async () => {
      const rows: Record<string, { ts: number; prob: number }[]> = {};
      let thr: number | undefined;
      let thrTs = -Infinity;
      for (const c of key.split(',')) {
        const r = await window.api.getStrategyEvals(day, 'vwap', c);
        if (!r.ok) continue;
        const xs: { ts: number; prob: number }[] = [];
        for (const x of r.rows) {
          if (x.mode !== mode) continue;
          const p = x.extra?.edge_prob;
          if (typeof p !== 'number' || !Number.isFinite(p)) continue;
          xs.push({ ts: x.ts, prob: p });
          const t = x.extra?.edge_thr;
          if (typeof t === 'number' && Number.isFinite(t) && x.ts > thrTs) (thr = t), (thrTs = x.ts);
        }
        rows[c] = xs.sort((a, b) => a.ts - b.ts);
      }
      if (alive) setSt({ day, rows, thr });
    })();
    return () => {
      alive = false;
    };
  }, [key, day, tick, mode]);
  return st;
}
