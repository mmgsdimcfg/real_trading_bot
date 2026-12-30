/*
 * Update log
 * - [2026-11-04] type=feat - Symbol board: current state of every watched symbol (last evaluation, stopping condition, depth reached
 *   today, position, realized P&L); sortable, filter by stopping condition / holdings; a click opens the pipeline for that symbol
 * - [2026-11-05] type=feat - "감시목록 편집" button opens the r004 watchlist editor (WatchlistEditor)
 * - [2026-11-11] type=feat - 사유 in Korean (shared/reasonKo; the code and the raw log line stay in the tooltip); fixed column
 *   widths (colgroup, table-layout fixed) so the table never scrolls sideways - 종목명 / 멈춘 조건 / 사유 / 최다 막힘 wrap instead
 * - [2026-11-13] type=fix - 감시 column says 보유 for every held symbol (bought today, carried over from an earlier day, or held
 *   outside the watchlist) instead of 졸업 / -; 제외 for a symbol taken off the watchlist by a restart; "보유 종목만" includes them
 * - [2026-11-13] type=feat - a row click opens the timeline of that symbol (was the pipeline), like the holdings tab
 * - [2026-11-13] type=feat - held state 'manual' (bought by hand today, "[HOLD SKIP] ... NOT_BOT_POSITION") also shows 보유
 * - [2026-11-20] type=feat - Compact board (user 2026-11-20): one line per symbol (long text cut with … and shown in full on hover),
 *   12.5 px text, half the cell padding, "오늘 최대 도달" + "오늘 최다 막힘" merged into one smaller column "오늘 도달 · 최다 막힘"
 *   (header click sorts by depth)
 * - [2026-11-27] type=feat - Column widths adjustable (user 2026-11-27): drag the right edge of a header cell (useColWidths, kept
 *   in localStorage); double click on an edge or "열 너비 초기화" = default widths. Wider than the window = sideways scroll
 * - [2026-12-01] type=feat - (user 2026-12-01: 청산 사유) 실현 손익 is every method's sells of the symbol: a sell of Edge AI / VWAP
 *   marks the cell with the method, and the tooltip lists each sell with its exit reason ("14:53:21 VWAP 손절 -5,258원 (VWAP_SL_1.27PCT)",
 *   a rule sell by its sell condition) - the same names as 매매 결과
 * - [2026-12-07] type=feat - (user) sum row on top of the board (shown rows): symbols, up / down, held, last result counts,
 *   symbols that passed every buy condition today, positions, realized P&L sum (sells in the tooltip)
 */

import { useMemo, useState } from 'react';
import { PriceTag } from '../components/PriceTag';
import { NxtMark } from '../components/NxtTag';
import { useStore } from '../store';
import { accountRow } from '../../../shared/accountHold';
import { staysHere, syncCode } from '../showCode';
import { condTitle, fmtInt, fmtKrw, pnlClass } from '../lib';
import { netTrades, realizedByCode } from '../../../shared/fees';
import { fmtKstTime } from '../../../shared/time';
import type { SymbolSummary, Trade } from '../../../shared/types';
import { sideExitKo, strategyOfTrade, TRADE_STRATEGY_SHORT } from '../../../shared/strategy';
import { WatchlistEditor } from '../components/WatchlistEditor';
import { reasonKo } from '../../../shared/reasonKo';
import { ColGrip, useColWidths, ColTr } from '../components/useColWidths';

type SortKey = 'code' | 'name' | 'price' | 'last' | 'cond' | 'depth' | 'blocks' | 'pnl';

const WATCH_LABEL: Record<string, string> = { active: '감시', backup: '백업', graduated: '졸업', dropped: '탈락', removed: '제외', unknown: '-' };
const HELD_TITLE: Record<string, string> = {
  carried: '이전 거래일에 매수해 넘어온 보유 종목 (오늘 매수분이 아니라 봇이 매도 평가를 하지 않음)',
  unmanaged: '감시목록에 없는 계좌 보유 종목 (봇이 관리하지 않음)',
  manual: '오늘 직접(MTS 등) 매수한 보유 종목 - 자동 매도 대상이 "봇 매수분만"이라 봇이 매도 평가를 하지 않음',
};
const WATCH_TITLE: Record<string, string> = {
  graduated: '오늘 매수 체결로 감시(신규 매수 평가)에서 빠짐',
  removed: '재시작 후 감시목록에 없음 (오늘 앞선 실행에서는 감시)',
};
/** default column widths (% of the table) */
const COL_PCT = [5.5, 10, 13, 4, 6, 5, 11, 21.5, 14, 5, 5];
const RESULT_LABEL: Record<string, string> = { pass: '✓ 전부 통과', fail: '✕ 막힘', hold: '… 대기' };

export function BoardView() {
  const snap = useStore((s) => s.snapshot);
  // [2026-11-30] "제세금 포함" (the switch of 보유 현황 / 매매 결과): realized per symbol net of the estimated costs when on
  const net = useStore((s) => s.feesIncluded);
  const realBy = useMemo(() => (net ? realizedByCode(netTrades(snap?.trades || [], true)) : null), [snap, net]);
  const realOf = (s: SymbolSummary) => (realBy ? (realBy.get(s.code) ?? s.realizedKrw) : s.realizedKrw);
  const conditions = useStore((s) => s.conditions);
  // [2026-12-01] (user 2026-12-01: 청산 사유 on this board) the sells behind 실현 손익 - every method's (the total is the symbol's), so
  // a sell that is not the rule trade's is marked with its method, and the tooltip lists each sell with its exit reason (as 매매 결과)
  const sellsBy = useMemo(() => {
    const m = new Map<string, Trade[]>();
    for (const t of netTrades(snap?.trades || [], net)) {
      if (t.side !== 'SELL') continue;
      const l = m.get(t.code) || [];
      l.push(t);
      m.set(t.code, l);
    }
    return m;
  }, [snap, net]);
  const sellLabel = (t: Trade) => {
    const st = strategyOfTrade(t);
    const ex = st !== 'rule' ? sideExitKo(t.reason) : '';
    return ex ? `${TRADE_STRATEGY_SHORT[st]} ${ex}` : `${st !== 'rule' ? `${TRADE_STRATEGY_SHORT[st]} ` : ''}${condTitle(conditions, 'sell', t.condKey)}`;
  };
  const select = useStore((s) => s.select);
  const setTab = useStore((s) => s.setTab);
  const selected = useStore((s) => s.selected);
  const quotes = useStore((s) => s.quotes);
  const [sort, setSort] = useState<{ k: SortKey; asc: boolean }>({ k: 'code', asc: true });
  const [condFilter, setCondFilter] = useState('');
  const [holdOnly, setHoldOnly] = useState(false);
  const [wlOpen, setWlOpen] = useState(false);
  const connected = useStore((s) => s.status.conn === 'connected');
  const total = conditions?.buy.length || 0;
  const cols = useColWidths('autoboth.boardCols', COL_PCT.length);

  const topBlock = (s: SymbolSummary) => Object.entries(s.blockCounts).sort((a, b) => b[1] - a[1])[0];
  const condsInUse = useMemo(() => [...new Set((snap?.symbols || []).map((s) => s.lastEval?.condKey).filter(Boolean) as string[])].sort(), [snap]);

  const rows = useMemo(() => {
    let list = [...(snap?.symbols || [])];
    if (condFilter) list = list.filter((s) => s.lastEval?.condKey === condFilter);
    if (holdOnly) list = list.filter((s) => s.position || s.held);
    const val = (s: SymbolSummary): number | string => {
      switch (sort.k) {
        case 'code': return s.code;
        case 'name': return s.name;
        case 'price': return quotes[s.code]?.pct ?? -1e9;
        case 'last': return s.lastEval?.ts || 0;
        case 'cond': return s.lastEval?.condKey || '';
        case 'depth': return s.furthestOrderToday;
        case 'blocks': return topBlock(s)?.[1] || 0;
        case 'pnl': return realOf(s);
      }
    };
    list.sort((a, b) => {
      const x = val(a);
      const y = val(b);
      const c = typeof x === 'number' && typeof y === 'number' ? x - y : String(x).localeCompare(String(y));
      return sort.asc ? c : -c;
    });
    return list;
  }, [snap, sort, condFilter, holdOnly, quotes, realBy]);

  const th = (i: number, k: SortKey | null, label: string, cls = '') => (
    <th className={cls} title={label} onClick={k ? () => setSort((s) => ({ k, asc: s.k === k ? !s.asc : true })) : undefined}>
      {label}
      {k && sort.k === k ? (sort.asc ? ' ▲' : ' ▼') : ''}
      <ColGrip cols={cols} i={i} />
    </th>
  );

  return (
    <div className="board">
      <div className="toolbar">
        <label>
          막힌 조건
          <select value={condFilter} onChange={(e) => setCondFilter(e.target.value)}>
            <option value="">전체</option>
            {condsInUse.map((k) => (
              <option key={k} value={k}>
                {condTitle(conditions, 'buy', k)}
              </option>
            ))}
          </select>
        </label>
        <label className="check">
          <input type="checkbox" checked={holdOnly} onChange={(e) => setHoldOnly(e.target.checked)} /> 보유 종목만
        </label>
        <span className="muted">
          {rows.length} / {snap?.symbols.length || 0} 종목 · 행을 누르면 타임라인으로 이동
        </span>
        <span className="muted">· 열 제목 경계를 끌면 너비 조절</span>
        {cols.widths && (
          <button onClick={cols.reset} title="모든 열을 기본 너비로 되돌립니다">
            열 너비 초기화
          </button>
        )}
        <button className="push-right" disabled={!connected} onClick={() => setWlOpen(true)} title="r004 감시목록 보기/고치기 (재시작 후 반영)">
          감시목록 편집
        </button>
      </div>
      {wlOpen && <WatchlistEditor onClose={() => setWlOpen(false)} />}
      <div className="table-wrap">
        <table className="grid board-grid" ref={cols.tableRef} style={cols.total ? { width: cols.total } : undefined}>
          <colgroup>
            {cols.perm.map((i) => (
              <col key={i} style={{ width: cols.widths ? cols.widths[i] : `${COL_PCT[i]}%` }} />
            ))}
          </colgroup>
          <thead>
            <ColTr cols={cols} head>
              {th(0, 'code', '코드')}
              {th(1, 'name', '종목명')}
              {th(2, 'price', '현재가 (전일 대비)', 'num')}
              {th(3, null, '감시')}
              {th(4, 'last', '마지막 평가')}
              {th(5, null, '상태')}
              {th(6, 'cond', '멈춘 조건')}
              {th(7, null, '사유')}
              {th(8, 'depth', '오늘 도달 · 최다 막힘')}
              {th(9, null, '보유', 'num')}
              {th(10, 'pnl', net ? '실현 손익 (제세금 포함)' : '실현 손익', 'num')}
            </ColTr>
          </thead>
          <tbody>
            {rows.length > 0 && (() => {
              // sum row (user 2026-12-07) over the shown rows (filters apply)
              const up = rows.filter((s) => (quotes[s.code]?.pct ?? 0) > 0).length;
              const down = rows.filter((s) => (quotes[s.code]?.pct ?? 0) < 0).length;
              const held = rows.filter((s) => s.position || s.held).length;
              const watching = rows.filter((s) => !s.position && !s.held && s.watch === 'active').length;
              const res: Record<string, number> = {};
              for (const s of rows) if (s.lastEval) res[s.lastEval.result] = (res[s.lastEval.result] || 0) + 1;
              const allPass = rows.filter((s) => total > 0 && s.furthestOrderToday >= total).length;
              const pos = rows.filter((s) => s.position || accountRow(snap, s.code)).length;
              const real = rows.reduce((a, s) => a + (realOf(s) || 0), 0);
              const sells = rows.reduce((a, s) => a + (sellsBy.get(s.code)?.length || 0), 0);
              return (
                <ColTr cols={cols} className="row-total nohover">
                  <td>합계</td>
                  <td>{rows.length}종목</td>
                  <td className="num" title="전일 대비 상승 / 하락 종목 수">
                    <span className={pnlClass(1)}>▲{up}</span> <span className={pnlClass(-1)}>▼{down}</span>
                  </td>
                  <td title={`감시 ${watching} · 보유 ${held}`}>보유 {held}</td>
                  <td />
                  <td title="마지막 평가 결과별 종목 수">
                    {(['pass', 'fail', 'hold'] as const).filter((k) => res[k]).map((k) => `${RESULT_LABEL[k].split(' ')[0]}${res[k]}`).join(' ')}
                  </td>
                  <td />
                  <td />
                  <td title="오늘 매수 조건을 전부 통과한 적이 있는 종목 수">전부 도달 {allPass}</td>
                  <td className="num">{pos ? `${pos}종목` : ''}</td>
                  <td className={`num ${pnlClass(real)}`} title={`매도 ${sells}건의 실현 손익 합`}>{real ? fmtKrw(real) : ''}</td>
                </ColTr>
              );
            })()}
            {rows.map((s) => {
              const tb = topBlock(s);
              const depth = s.furthestOrderToday >= total ? '전부' : `${s.furthestOrderToday + 1}/${total}`;
              const ev = s.lastEval;
              return (
                <ColTr cols={cols}
                  key={s.code}
                  className={s.code === selected ? 'sel' : ''}
                  onClick={() => {
                    select(s.code);
                    syncCode(s.code);
                    if (!staysHere()) setTab('timeline');
                  }}
                >
                  <td className="mono">{s.code}</td>
                  <td title={s.name}>
                    {s.name} {s.nxt && <NxtMark />}
                  </td>
                  <td className="num">
                    <PriceTag code={s.code} />
                  </td>
                  <td title={s.position ? '오늘 매수해 보유 중' : s.held ? HELD_TITLE[s.held] : WATCH_TITLE[s.watch] || ''}>
                    {s.position || s.held ? '보유' : WATCH_LABEL[s.watch]}
                  </td>
                  <td className="mono">{fmtKstTime(ev?.ts)}</td>
                  <td className={`res-${ev?.result || ''}`}>{ev ? RESULT_LABEL[ev.result] || ev.result : '-'}</td>
                  <td title={ev && ev.condKey !== 'ORDER' ? condTitle(conditions, 'buy', ev.condKey) : undefined}>{ev && ev.condKey !== 'ORDER' ? condTitle(conditions, 'buy', ev.condKey) : ev ? '주문 단계' : '-'}</td>
                  <td className="reason" title={ev ? `${ev.reason}\n${ev.raw}` : ''}>
                    {ev?.reason ? reasonKo(ev.reason) || ev.reason : '-'}
                  </td>
                  <td className="today" title={`오늘 최대 도달 ${depth} · 최다 막힘 ${tb ? `${condTitle(conditions, 'buy', tb[0])} (${fmtInt(tb[1])}회)` : '-'}`}>
                    <b>{depth}</b> · {tb ? `${fmtInt(tb[1])}회 ${condTitle(conditions, 'buy', tb[0])}` : '-'}
                  </td>
                  <td className="num">
                    {(() => {
                      const a = accountRow(snap, s.code);
                      return a ? `${a.qty}주 @ ${fmtInt(a.avg)}` : s.position ? `${s.position.qty}주 @ ${fmtInt(s.position.buyPrice)}` : '';
                    })()}
                  </td>
                  {(() => {
                    const sells = sellsBy.get(s.code) || [];
                    const others = [...new Set(sells.map(strategyOfTrade).filter((m) => m !== 'rule'))];
                    // the bot's reason code beside the name (a text reason - a hand sale - is the name already)
                    const tip = sells.map((t) => `${fmtKstTime(t.ts)} ${sellLabel(t)} ${fmtKrw(t.pnlKrw)}${t.reason && /^[A-Z0-9_.]+$/.test(t.reason) ? ` (${t.reason})` : ''}`).join('\n');
                    return (
                      <td className={`num ${pnlClass(realOf(s))}`} title={tip || undefined}>
                        {others.length > 0 && <small className="muted">{others.map((m) => TRADE_STRATEGY_SHORT[m]).join('·')} </small>}
                        {realOf(s) ? fmtKrw(realOf(s)) : ''}
                      </td>
                    );
                  })()}
                </ColTr>
              );
            })}
            {!rows.length && (
              <ColTr cols={cols}>
                <td colSpan={11} className="muted center">
                  표시할 종목이 없습니다.
                </td>
              </ColTr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
