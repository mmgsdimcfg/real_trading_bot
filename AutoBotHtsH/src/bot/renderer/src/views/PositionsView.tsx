/*
 * Update log
 * - [2026-11-11] type=feat - 보유 현황 tab: every symbol with an open position (snapshot positions from the buy_sell log) with the
 *   buy time / price / quantity, the current price (market:quote per held code, refreshed every 10 s while the tab is open), the
 *   unrealized P&L in KRW and percent, the holding time and the last sell evaluation. KPIs on top (positions, invested amount,
 *   unrealized total, today's realized total). "제세금 포함" (shared with the trade-results tab) subtracts the estimated
 *   commission + sell tax (shared/fees). A row opens the symbol on the timeline
 * - [2026-11-13] type=feat - the whole account, split by who bought it: rows come from r016 `holdings` (the r003 account sync +
 *   the r023 ledger) - every held symbol with its quantity as 봇 / 직접(MTS) / 혼합, the two quantities, the account's average
 *   price. Filter 전체 / 봇 매수 / 직접 매수 (a mixed holding shows in both with that side's quantity). Symbols the bot bought
 *   today keep their buy time and last sell evaluation from the log. Falls back to the log-only view (bot buys of today) when the
 *   server has no holdings snapshot yet (older server code, or r003 not started since the update)
 * - [2026-11-18] type=perf - Holdings and the KIS prices of held symbols: the last answers (dataCache, quotes shared with the chart
 *   tab) are shown at once when the tab is opened again, then refreshed
 * - [2026-11-27] type=feat - Column widths adjustable by dragging a header edge (useColWidths; double click / 열 너비 초기화 = default)
 * - [2026-11-30] type=feat - 매매 방식별 (user 2026-11-30): the 구분 cell names the method of today's bot buy (규칙 / Edge AI / VWAP), and a
 *   line under the KPIs gives per method the unrealized (bot quantity) and today's realized P&L, plus 이전 매수 (bot holdings not
 *   bought today) and 직접 - all following "제세금 포함"
 * - [2026-12-01] type=fix - (user 2026-12-01) "마지막 매도 평가" of a holding Edge AI / VWAP bought today = that method's own sell
 *   side (shared/sideTimeline sideSellNote: its exit decision "청산 결정 · 손절 (VWAP_SL_1.27PCT)" or its last holding check with
 *   손익 / 익절 / 손절) - it showed the rule trade's evaluation, which does not sell those quantities
 */

import { useEffect, useMemo, useState } from 'react';
import { NxtMark } from '../components/NxtTag';
import { useStore } from '../store';
import { mergeHoldings } from '../../../shared/accountHold';
import { staysHere, syncCode } from '../showCode';
import { ColGrip, ColGroup, ColReset, colTable, useColWidths, ColTr } from '../components/useColWidths';
import { peek, put, storedAt } from '../dataCache';
import { condTitle, fmtInt, fmtKrw, fmtPct, pnlClass } from '../lib';
import { fmtKstTime } from '../../../shared/time';
import { feeLabel, netTrades, pnlKrw, pnlPct } from '../../../shared/fees';
import { positionsRowsCsv } from '../../../shared/csvExport';
import { strategyOfTrade, strategySummary, TRADE_STRATEGIES, TRADE_STRATEGY_KO, TRADE_STRATEGY_SHORT, type TradeStrategy } from '../../../shared/strategy';
import { sideSellNote } from '../../../shared/sideTimeline';
import type { MarketQuote } from '../../../shared/price';
import type { HoldingsDoc } from '../../../shared/control';
import type { SymbolSummary } from '../../../shared/types';

const QUOTE_EVERY_MS = 10000;
const HOLDINGS_EVERY_MS = 30000;

type Origin = 'bot' | 'manual' | 'mixed';
type OriginFilter = 'all' | 'bot' | 'manual';
const ORIGIN_KO: Record<Origin, string> = { bot: '봇', manual: '직접', mixed: '혼합' };
const ORIGIN_TITLE: Record<Origin, string> = {
  bot: 'AutoBot 이 매수한 수량입니다',
  manual: 'MTS / HTS 등에서 직접 매수한 수량입니다 (봇 매수 주문 없이 계좌에 늘어난 수량)',
  mixed: '같은 종목을 봇과 직접 매수로 함께 보유 중입니다',
};

interface Row {
  code: string;
  name: string;
  nxt: boolean;
  origin: Origin;
  qty: number;
  botQty: number;
  manualQty: number;
  buyPrice: number;
  buyTs?: number;
  sym?: SymbolSummary;
}

const holdText = (buyTs: number, now: number) => {
  const s = Math.max(0, Math.floor((now - buyTs) / 1000));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  return h ? `${h}시간 ${m}분` : `${m}분`;
};

const ageText = (sec: number | null | undefined) => {
  if (sec === null || sec === undefined) return '';
  if (sec < 90) return `${Math.round(sec)}초 전`;
  if (sec < 5400) return `${Math.round(sec / 60)}분 전`;
  return `${Math.round(sec / 3600)}시간 전`;
};

export function PositionsView() {
  const posCols = useColWidths('autoboth.cols.posCols', 10);
  const snap = useStore((s) => s.snapshot);
  const conditions = useStore((s) => s.conditions);
  const status = useStore((s) => s.status);
  const select = useStore((s) => s.select);
  const setTab = useStore((s) => s.setTab);
  const net = useStore((s) => s.feesIncluded);
  const setNet = useStore((s) => s.setFeesIncluded);
  const [quotes, setQuotes] = useState<Record<string, { q?: MarketQuote; error?: string; at: number }>>({});
  const [doc, setDocState] = useState<HoldingsDoc | null>(() => peek<HoldingsDoc>('positions:holdings') || null);
  const setDoc = (v: HoldingsDoc) => setDocState(put('positions:holdings', v));
  const [now, setNow] = useState(Date.now());
  const [docErr, setDocErr] = useState<string | undefined>();
  const [filter, setFilter] = useState<OriginFilter>('all');
  const [csvMsg, setCsvMsg] = useState('');
  const connected = status.conn === 'connected';
  const hasHtsOrder = typeof window !== 'undefined' && !!(window as unknown as { hts?: { orderPlace?: unknown } }).hts?.orderPlace;

  // account holdings with the bot's / hand-bought quantity (r016 holdings: a file r003 writes at every account sync)
  useEffect(() => {
    if (!connected) return;
    let alive = true;
    const load = async () => {
      const r = await window.api.ctlHoldings();
      if (!alive) return;
      if (r.ok && r.data) {
        setDoc(r.data);
        setDocErr(undefined);
      } else setDocErr(r.error || '보유 현황을 읽지 못했습니다');
    };
    void load();
    const t = setInterval(() => void load(), HOLDINGS_EVERY_MS);
    return () => {
      alive = false;
      clearInterval(t);
    };
  }, [connected]);

  const symByCode = useMemo(() => new Map((snap?.symbols || []).map((s) => [s.code, s])), [snap]);
  const fromAccount = !!doc?.available;

  const allRows = useMemo<Row[]>(() => {
    if (doc?.available) {
      return mergeHoldings(doc.holdings, snap?.account)
        .filter((h) => h.qty > 0)
        .map((h) => {
          const sym = symByCode.get(h.code);
          const origin: Origin = h.bot_qty <= 0 ? 'manual' : h.manual_qty <= 0 ? 'bot' : 'mixed';
          const t = h.buy_time ? Date.parse(h.buy_time) : NaN;
          return {
            code: h.code,
            name: h.name || sym?.name || '',
            nxt: !!sym?.nxt,
            origin,
            qty: h.qty,
            botQty: h.bot_qty,
            manualQty: h.manual_qty,
            buyPrice: h.avg_price,
            buyTs: sym?.position?.buyTs ?? (Number.isFinite(t) ? t : undefined),
            sym,
          };
        });
    }
    // no account snapshot on this server: today's bot buys from the trade log (the view before 2026-11-13)
    return (snap?.symbols || [])
      .filter((s) => s.position && s.position.qty > 0)
      .map((s) => ({
        code: s.code,
        name: s.name,
        nxt: !!s.nxt,
        origin: 'bot' as Origin,
        qty: s.position!.qty,
        botQty: s.position!.qty,
        manualQty: 0,
        buyPrice: s.position!.buyPrice,
        buyTs: s.position!.buyTs,
        sym: s,
      }));
  }, [doc, snap, symByCode]);

  const codesKey = allRows.map((r) => r.code).join(',');
  /** [2026-11-30] the method of today's last bot buy of each code (the holding's bot part belongs to it) */
  const methodOf = useMemo(() => {
    const m = new Map<string, TradeStrategy>();
    for (const t of [...(snap?.trades || [])].sort((a, b) => a.ts - b.ts)) if (t.side === 'BUY') m.set(t.code, strategyOfTrade(t));
    return m;
  }, [snap]);

  // current prices: one market:quote per held code, every 10 s while this tab is open (main caches 8 s in market hours)
  useEffect(() => {
    if (!codesKey || !connected) return;
    let alive = true;
    // kept prices (dataCache, also filled by the chart tab) first, refreshed one by one below
    const kept: Record<string, { q?: MarketQuote; at: number }> = {};
    for (const code of codesKey.split(',')) {
      const q = peek<MarketQuote>(`quote:${code}`);
      if (q) kept[code] = { q, at: storedAt(`quote:${code}`) };
    }
    if (Object.keys(kept).length) setQuotes((m) => ({ ...kept, ...m }));
    const load = async () => {
      for (const code of codesKey.split(',')) {
        const r = await window.api.getQuote(code);
        if (r.ok && r.data) put(`quote:${code}`, r.data);
        if (!alive) return;
        setQuotes((m) => ({ ...m, [code]: { q: r.ok ? r.data : undefined, error: r.ok ? undefined : r.error, at: Date.now() } }));
      }
      setNow(Date.now());
    };
    void load();
    const t = setInterval(() => void load(), QUOTE_EVERY_MS);
    return () => {
      alive = false;
      clearInterval(t);
    };
  }, [codesKey, connected]);
  useEffect(() => {
    const t = setInterval(() => setNow(Date.now()), 30000);
    return () => clearInterval(t);
  }, []);

  // the quantity a row counts for: the whole holding, or only the bot's / the hand-bought part under that filter
  const rows = useMemo(
    () =>
      allRows
        .map((r) => ({ r, shown: filter === 'bot' ? r.botQty : filter === 'manual' ? r.manualQty : r.qty }))
        .filter((x) => x.shown > 0)
        .map(({ r, shown }) => {
          const q = quotes[r.code]?.q;
          const live = q?.price && q.price > 0 ? q.price : undefined;
          const snapPrice = doc?.available ? doc.holdings.find((h) => h.code === r.code)?.current_price : undefined;
          const price = live ?? (snapPrice && snapPrice > 0 ? snapPrice : undefined);
          const krw = price !== undefined && r.buyPrice > 0 ? pnlKrw(r.buyPrice, price, shown, net) : undefined;
          const pct = price !== undefined && r.buyPrice > 0 ? pnlPct(r.buyPrice, price, shown, net) : undefined;
          return { r, shown, price, live: live !== undefined, krw, pct, invested: r.buyPrice * shown, err: quotes[r.code]?.error };
        }),
    [allRows, filter, quotes, net, doc],
  );
  const invested = rows.reduce((a, x) => a + x.invested, 0);
  const priced = rows.filter((x) => x.krw !== undefined);
  const unrealized = priced.reduce((a, x) => a + (x.krw || 0), 0);
  const realized = (snap?.trades || []).filter((t) => t.side === 'SELL').reduce((a, t) => a + (net && t.buyPrice && t.price && t.qty ? pnlKrw(t.buyPrice, t.price, t.qty, true) : t.pnlKrw || 0), 0);
  const quoteErr = rows.find((x) => x.err)?.err;
  // [2026-11-30] per method: unrealized of the bot quantity (whatever the filter) and today's realized, both by the switch
  const byMethod = useMemo(() => {
    const ev: Record<TradeStrategy | 'prev' | 'manual', number> = { rule: 0, edge: 0, vwap: 0, prev: 0, manual: 0 };
    const has: Record<TradeStrategy | 'prev' | 'manual', boolean> = { rule: false, edge: false, vwap: false, prev: false, manual: false };
    for (const r of allRows) {
      const q = quotes[r.code]?.q;
      const snapPrice = doc?.available ? doc.holdings.find((h) => h.code === r.code)?.current_price : undefined;
      const price = q?.price && q.price > 0 ? q.price : snapPrice && snapPrice > 0 ? snapPrice : undefined;
      if (price === undefined || !(r.buyPrice > 0)) continue;
      if (r.botQty > 0) {
        const k = methodOf.get(r.code) ?? 'prev';
        ev[k] += pnlKrw(r.buyPrice, price, r.botQty, net);
        has[k] = true;
      }
      if (r.manualQty > 0) (ev.manual += pnlKrw(r.buyPrice, price, r.manualQty, net)), (has.manual = true);
    }
    const real = strategySummary(netTrades(snap?.trades || [], net));
    return { ev, has, real };
  }, [allRows, quotes, doc, methodOf, net, snap]);
  const botShares = allRows.reduce((a, r) => a + (r.botQty > 0 ? 1 : 0), 0);
  const manualShares = allRows.reduce((a, r) => a + (r.manualQty > 0 ? 1 : 0), 0);
  const stale = fromAccount && (!doc!.running || (doc!.age_seconds ?? 0) > 300);

  return (
    <div className="trades positions">
      <div className="kpis">
        <div className="kpi">
          <span>보유 종목</span>
          <b>{rows.length}종목</b>
          {fromAccount && (
            <small>
              봇 {botShares} · 직접 {manualShares}
            </small>
          )}
        </div>
        <div className="kpi">
          <span>투자 금액 (매수가 기준)</span>
          <b>{fmtInt(invested)}원</b>
        </div>
        <div className="kpi">
          <span>평가 손익 합계{net ? ' (제세금 포함)' : ''}</span>
          <b className={pnlClass(unrealized)}>{priced.length ? fmtKrw(unrealized) : '-'}</b>
          {priced.length < rows.length && <small>{rows.length - priced.length}종목 현재가 없음</small>}
        </div>
        <div className="kpi">
          <span>오늘 실현 손익{net ? ' (제세금 포함)' : ''}</span>
          <b className={pnlClass(realized)}>{fmtKrw(realized)}</b>
        </div>
        {fromAccount && (
          <label title="봇 매수 / 직접 매수는 수량 기준입니다. 같은 종목을 함께 보유하면 양쪽에 그 수량만큼 나옵니다.">
            구분{' '}
            <select value={filter} onChange={(e) => setFilter(e.target.value as OriginFilter)}>
              <option value="all">전체</option>
              <option value="bot">봇 매수</option>
              <option value="manual">직접 매수 (MTS)</option>
            </select>
          </label>
        )}
        <label className="check fee-switch" title={`평가 손익에서 예상 거래 비용을 뺍니다: ${feeLabel()} (봇 설정 r001과 같은 비율)`}>
          <input type="checkbox" checked={net} onChange={(e) => setNet(e.target.checked)} /> 제세금 포함
        </label>
        <button
          type="button"
          className="chip link"
          disabled={!rows.length}
          title="보유 현황 표를 CSV 파일로 저장합니다"
          onClick={() =>
            void window.api
              .saveText(
                `보유현황_${snap?.date || 'today'}${net ? '_제세금포함' : ''}.csv`,
                positionsRowsCsv(
                  rows.map((x) => ({
                    code: x.r.code,
                    name: x.r.name || x.r.code,
                    origin: ORIGIN_KO[x.r.origin],
                    buyTs: x.r.buyTs,
                    buyPrice: x.r.buyPrice,
                    qty: x.shown,
                    price: x.price,
                    krw: x.krw,
                    pct: x.pct,
                  })),
                  net,
                ),
              )
              .then((res) => setCsvMsg(res.ok ? `저장했습니다: ${res.path}` : res.canceled ? '' : `저장 실패: ${res.error || '오류'}`))
          }
        >
          CSV 저장
        </button>
        {csvMsg && <span className="muted small">{csvMsg}</span>}
      </div>
      <p className="small pos-methods" style={{ margin: '0 16px 6px' }} title={`매매 방식 = 오늘 그 종목을 산 봇 매매 방식. 평가 = 봇 수량 기준, 실현 = 오늘 매도${net ? ` - ${feeLabel()} 차감` : ''}`}>
        <span className="muted">방식별{net ? ' (제세금 포함)' : ''}</span>
        {TRADE_STRATEGIES.map((m) => {
          const ev = byMethod.has[m] ? byMethod.ev[m] : undefined;
          const rz = byMethod.real[m];
          if (ev === undefined && !rz.sells) return null;
          return (
            <span key={m}>
              {' · '}
              <b>{TRADE_STRATEGY_KO[m]}</b> 평가 <span className={pnlClass(ev)}>{ev === undefined ? '-' : fmtKrw(ev)}</span> / 실현 <span className={pnlClass(rz.sells ? rz.pnlKrw : undefined)}>{rz.sells ? fmtKrw(rz.pnlKrw) : '-'}</span>
            </span>
          );
        })}
        {byMethod.has.prev && (
          <span title="이전 거래일에 봇이 산 보유분 (오늘 매수 기록이 없어 방식을 알 수 없음)">
            {' · '}
            <b>이전 매수</b> 평가 <span className={pnlClass(byMethod.ev.prev)}>{fmtKrw(byMethod.ev.prev)}</span>
          </span>
        )}
        {byMethod.has.manual && (
          <span>
            {' · '}
            <b>직접</b> 평가 <span className={pnlClass(byMethod.ev.manual)}>{fmtKrw(byMethod.ev.manual)}</span>
          </span>
        )}
      </p>
      {fromAccount && (
        <p className={stale ? 'badge-warn' : 'muted small'} style={{ margin: '0 16px 6px' }}>
          계좌 보유 기준 {doc!.updated_at?.replace('T', ' ')} ({ageText(doc!.age_seconds)})
          {!doc!.running ? ' · r003 이 꺼져 있어 마지막으로 읽은 계좌 상태입니다' : stale ? ' · 계좌 동기화가 늦고 있습니다' : ''}
          {doc!.auto_sell_scope ? ` · 자동 매도 대상: ${doc!.auto_sell_scope === 'all' ? '직접 매수분 포함' : '봇 매수분만'}` : ''}
        </p>
      )}
      {!fromAccount && connected && (
        <p className="muted small" style={{ padding: '0 16px' }}>
          {docErr
            ? `계좌 보유 현황을 읽지 못해 오늘 봇 매수분만 표시합니다: ${docErr}`
            : doc
              ? '계좌 보유 스냅샷이 아직 없습니다 (r003 을 이 버전으로 한 번 시작하면 직접 매수분까지 표시됩니다). 지금은 오늘 봇 매수분만 표시합니다.'
              : ''}
        </p>
      )}
      {quoteErr && <p className="muted small" style={{ padding: '0 16px' }}>현재가: {quoteErr}</p>}
      <div className="table-wrap">
        <ColReset cols={posCols} />
        <table {...colTable(posCols, 'grid')}>
          <ColGroup cols={posCols} />
          <thead>
            <ColTr cols={posCols} head>
              <th>종목<ColGrip cols={posCols} i={0} /></th>
              <th>구분<ColGrip cols={posCols} i={1} /></th>
              <th>매수 시각<ColGrip cols={posCols} i={2} /></th>
              <th>보유 시간<ColGrip cols={posCols} i={3} /></th>
              <th className="num">{fromAccount ? '평균 매수가' : '매수가'}<ColGrip cols={posCols} i={4} /></th>
              <th className="num">수량<ColGrip cols={posCols} i={5} /></th>
              <th className="num">현재가<ColGrip cols={posCols} i={6} /></th>
              <th className="num">평가 손익{net ? ' (순)' : ''}<ColGrip cols={posCols} i={7} /></th>
              <th className="num">수익률<ColGrip cols={posCols} i={8} /></th>
              <th>마지막 매도 평가<ColGrip cols={posCols} i={9} /></th>
            </ColTr>
          </thead>
          <tbody>
            {rows.length > 0 &&
              (() => {
                // [2026-12-07] (user 2026-12-07) the sum of the rows below on top: bought amount (buy price x the quantity shown),
                // value at the current price, evaluated P/L sum and its rate over the bought amount (rows without a price are left out)
                let cost = 0;
                let value = 0;
                let krwSum = 0;
                let n = 0;
                let up = 0;
                let down = 0;
                for (const x of rows) {
                  if (x.price === undefined || x.krw === undefined || !x.r.buyPrice || !x.shown) continue;
                  cost += x.r.buyPrice * x.shown;
                  value += x.price * x.shown;
                  krwSum += x.krw;
                  n += 1;
                  if (x.krw > 0) up += 1;
                  else if (x.krw < 0) down += 1;
                }
                const pct = cost > 0 ? (krwSum / cost) * 100 : undefined;
                return (
                  <ColTr cols={posCols} className="row-total nohover" title={`보유 합계 - 현재가가 있는 ${n}종목${net ? ' (제세금 포함)' : ''}, 수익률 = 평가 손익 합 / 매수 총액`}>
                    <td>
                      합계 {rows.length}종목
                    </td>
                    <td>
                      이익 {up} / 손실 {down}
                    </td>
                    <td />
                    <td />
                    <td className="num" title="매수 총액 (매수가 x 수량)">
                      <small className="muted">총 </small>
                      {cost ? fmtInt(cost) : '-'}
                    </td>
                    <td />
                    <td className="num" title="평가 총액 (현재가 x 수량)">
                      <small className="muted">총 </small>
                      {value ? fmtInt(value) : '-'}
                    </td>
                    <td className={`num ${pnlClass(krwSum)}`}>{n ? fmtKrw(krwSum) : '-'}</td>
                    <td className={`num ${pnlClass(pct)}`}>{fmtPct(pct)}</td>
                    <td />
                  </ColTr>
                );
              })()}
            {rows.map(({ r, shown, price, live, krw, pct }) => {
              const today = r.buyTs !== undefined && new Date(r.buyTs).toDateString() === new Date(now).toDateString();
              const ls = r.sym?.lastSell;
              // [2026-12-01] a holding a side method bought today: that method's own check / exit decision (its sells follow its rules)
              const m = r.botQty > 0 ? methodOf.get(r.code) : undefined;
              const sideNote = m && m !== 'rule' ? sideSellNote(r.sym?.side?.[m]) : null;
              return (
                <ColTr cols={posCols}
                  key={r.code}
                  onClick={() => {
                    select(r.code);
                    syncCode(r.code);
                    if (!staysHere()) setTab('timeline');
                  }}
                >
                  <td>
                    <b>{r.code}</b> {r.name} {r.nxt && <NxtMark />}
                  </td>
                  <td title={`${ORIGIN_TITLE[r.origin]}${r.botQty > 0 && methodOf.get(r.code) ? ` - 오늘 ${TRADE_STRATEGY_KO[methodOf.get(r.code)!]}로 매수` : ''}`}>
                    <span className={`origin origin-${r.origin}`}>{ORIGIN_KO[r.origin]}</span>
                    {r.botQty > 0 && methodOf.get(r.code) && <small className="muted"> {TRADE_STRATEGY_SHORT[methodOf.get(r.code)!]}</small>}
                  </td>
                  <td className="mono">{r.buyTs === undefined ? '-' : today ? fmtKstTime(r.buyTs) : '이전 거래일'}</td>
                  <td>{r.buyTs !== undefined ? holdText(r.buyTs, now) : '-'}</td>
                  <td className="num">{fmtInt(r.buyPrice)}</td>
                  <td className="num" title={r.origin === 'mixed' ? `계좌 ${r.qty}주 = 봇 ${r.botQty}주 + 직접 ${r.manualQty}주` : ''}>
                    {fmtInt(shown)}
                    {r.origin === 'mixed' && filter === 'all' && (
                      <small className="muted">
                        {' '}
                        (봇 {fmtInt(r.botQty)} · 직접 {fmtInt(r.manualQty)})
                      </small>
                    )}
                  </td>
                  <td className="num" title={live ? (quotes[r.code]?.q?.asof ? `기준 ${quotes[r.code]!.q!.asof}` : '') : price !== undefined ? '계좌 동기화 시점의 가격' : ''}>
                    {price !== undefined ? fmtInt(price) : '-'}
                  </td>
                  <td className={`num ${pnlClass(krw)}`}>{fmtKrw(krw)}</td>
                  <td className={`num ${pnlClass(pct)}`}>{fmtPct(pct)}</td>
                  {(() => {
                    const reasonTitle = sideNote ? sideNote.raw : ls?.raw || '';
                    const reasonText = sideNote
                      ? `${fmtKstTime(sideNote.ts)} [${TRADE_STRATEGY_SHORT[m!]}] ${sideNote.text}`
                      : ls
                        ? `${fmtKstTime(ls.ts)} ${condTitle(conditions, 'sell', ls.condKey)}${ls.reason ? ` · ${ls.reason}` : ''}`
                        : '-';
                    return (
                      <td className="reason" title={reasonTitle}>
                        {hasHtsOrder ? (
                          <span style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6 }}>
                            <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{reasonText}</span>
                            <button
                              className="mini"
                              title="주문창에서 이 종목의 매도 주문을 현재가로 준비합니다 (확인은 주문창에서)"
                              onClick={(e) => {
                                e.stopPropagation();
                                window.dispatchEvent(new CustomEvent('hts-open-order', { detail: { code: r.code, side: 'sell', price: price ?? r.buyPrice } }));
                              }}
                            >
                              매도
                            </button>
                          </span>
                        ) : (
                          reasonText
                        )}
                      </td>
                    );
                  })()}
                </ColTr>
              );
            })}
            {!rows.length && (
              <ColTr cols={posCols} className="nohover">
                <td colSpan={10} className="muted center">
                  {filter === 'all' ? '보유 중인 종목이 없습니다.' : filter === 'bot' ? '봇이 매수한 보유 종목이 없습니다.' : '직접 매수한 보유 종목이 없습니다.'}
                </td>
              </ColTr>
            )}
          </tbody>
        </table>
      </div>
      <p className="muted small" style={{ padding: '8px 16px' }}>
        {fromAccount
          ? '보유 수량과 평균 매수가는 계좌 조회(r003 계좌 동기화) 기준입니다. 봇 / 직접 구분은 수량 기준이며, 봇 매수 주문이 걸려 있던 동안 늘어난 수량을 봇 매수분으로 봅니다. 같은 종목을 함께 보유하면 평균 매수가는 두 매수분을 합친 값입니다. '
          : '보유 수량과 매수가는 매매 로그(buy_sell)의 체결 기준입니다. '}
        현재가는 KIS 현재가 조회(10초마다)이며, 제세금은 {feeLabel()} 로 추정합니다.
      </p>
    </div>
  );
}
