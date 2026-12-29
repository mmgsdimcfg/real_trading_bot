/*
 * Update log
 * - [2026-12-29] type=feat owner=claude - (user 2026-12-29) 매매 결과 > 통합 내역: the account's filled orders of the day (bot + direct) by
 *   order time, a state per symbol, the P&L of handed-over symbols apart (shared/unifiedTrades). AutoBotHtsH only: the fills come from
 *   its order window's inquiry (window.hts.orderFills). Read when opened, on 새로 읽기, and every REFRESH_MS on the live day.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useStore } from '../store';
import { staysHere, syncCode } from '../showCode';
import { fmtInt, fmtKrw, fmtPct, pnlClass } from '../lib';
import { fmtKstTime } from '../../../shared/time';
import { ColGrip, ColGroup, ColReset, colTable, useColWidths, ColTr } from '../components/useColWidths';
import { TRADE_STRATEGY_SHORT } from '../../../shared/strategy';
import { buildUnified, ORDER_BY_KO, SALE_KIND_KO, SALE_KINDS, unifiedCsv, type AccountFill, type SymbolState } from '../../../shared/unifiedTrades';
import type { Snapshot, Trade } from '../../../shared/types';

type Res<T> = { ok: true; data: T } | { ok: false; error: string };
interface HtsFills {
  orderFills(ymd?: string): Promise<Res<AccountFill[]>>;
  orderBalance(): Promise<Res<{ holdings: { code: string; qty: number }[] }>>;
}
const hts = (): HtsFills | undefined => (typeof window === 'undefined' ? undefined : (window as unknown as { hts?: HtsFills }).hts);
/** the account's fills can be asked for (AutoBotHtsH; AutoBotH has no account inquiry) */
export const unifiedReady = (): boolean => !!hts()?.orderFills;

/** the account inquiries share the app key's calls per second with the bot: once a minute is enough */
const REFRESH_MS = 60_000;

const STATE_CLASS: Record<SymbolState, string> = {
  '보유 중': 'strat-vwap',
  '봇 청산': 'strat-rule',
  '직접 매도': 'strat-edge',
  '봇 청산 + 직접 매도': 'strat-edge',
  '직접 관리': 'strat-edge',
  '직접 관리 · 매도 끝': 'strat-edge',
  '직접 매매': 'strat-rule',
  '확인 중': 'strat-rule',
};
const STATE_TIP: Record<SymbolState, string> = {
  '보유 중': '봇이 산 주식을 봇이 아직 보유하고 있습니다',
  '봇 청산': '봇이 산 주식을 봇이 모두 팔았습니다',
  '직접 매도': '봇이 산 주식을 직접(MTS / 주문 창) 팔았습니다',
  '봇 청산 + 직접 매도': '봇이 산 주식의 일부는 봇이, 일부는 직접 팔았습니다',
  '직접 관리': '봇 보유 종목을 직접 추가 매수해 봇이 손을 뗀 종목입니다. 봇은 손절 / 익절을 하지 않습니다',
  '직접 관리 · 매도 끝': '직접 관리로 넘어간 뒤 모두 판 종목입니다',
  '직접 매매': '봇이 거래하지 않은 종목입니다',
  '확인 중': '봇 기록에서 아직 확인하지 못했습니다',
};

export function UnifiedTrades({ day, live, snap, trades, net }: { day: string; live: boolean; snap: Snapshot | null; trades: Trade[]; net: boolean }) {
  const [res, setRes] = useState<{ day: string; fills: AccountFill[]; held: Map<string, number> | null; at: number } | null>(null);
  const [err, setErr] = useState<{ day: string; text: string } | null>(null);
  const [busy, setBusy] = useState(false);
  const [who, setWho] = useState<'all' | 'bot' | 'hand'>('all');
  const [code, setCode] = useState('');
  const [csvMsg, setCsvMsg] = useState('');
  const select = useStore((s) => s.select);
  const setTab = useStore((s) => s.setTab);
  const symCols = useColWidths('autoboth.cols.unifiedSymbols', 7);
  const cols = useColWidths('autoboth.cols.unifiedFills', 11);
  /** only the newest request may set the state (the day can change while one runs) */
  const seq = useRef(0);

  const read = useCallback(async () => {
    const api = hts();
    if (!api || !day) return;
    const my = ++seq.current;
    setBusy(true);
    const fail = (e: unknown) => ({ ok: false as const, error: e instanceof Error ? e.message : String(e) });
    const f = await api.orderFills(day).catch(fail);
    const b = live && f.ok ? await api.orderBalance().catch(fail) : null;
    if (my !== seq.current) return;
    setBusy(false);
    if (!f.ok) {
      setErr({ day, text: f.error || '계좌 체결을 읽지 못했습니다' });
      return;
    }
    setErr(null);
    setRes({ day, fills: f.data, held: b?.ok ? new Map(b.data.holdings.map((h) => [h.code, h.qty])) : null, at: Date.now() });
  }, [day, live]);

  useEffect(() => {
    setCode('');
    setCsvMsg('');
    void read();
    const t = live ? setInterval(() => { if (!document.hidden) void read(); }, REFRESH_MS) : undefined;
    return () => {
      seq.current++;
      clearInterval(t);
    };
  }, [read, live]);

  const cursor = snap?.replay?.cursor ?? null;
  const data = res?.day === day ? res : null;
  const u = useMemo(() => {
    if (!data) return null;
    return buildUnified({
      date: day,
      fills: data.fills,
      book: snap?.orderBook,
      trades,
      held: data.held,
      net,
      now: live ? data.at : cursor ?? Infinity,
    });
  }, [data, day, snap, trades, net, live, cursor]);
  const states = useMemo(() => new Map((u?.symbols || []).map((s) => [s.code, s.state as string])), [u]);
  const rows = (u?.rows || []).filter((r) => (who === 'all' || r.by === who) && (!code || r.code === code));
  const total = SALE_KINDS.reduce((n, k) => n + (u?.sums[k].pnl || 0), 0);
  const unknown = SALE_KINDS.reduce((n, k) => n + (u?.sums[k].unknown || 0), 0);
  const go = (c: string) => {
    select(c);
    syncCode(c);
    if (!staysHere()) setTab('timeline');
  };

  return (
    <div className="table-wrap unified" aria-label="통합 내역">
      <h4>통합 내역 (봇 + 직접 주문 · 주문 시각순)</h4>
      <div className="strat-bar">
        <div className="seg" role="group" aria-label="주문 주체">
          {(['all', 'bot', 'hand'] as const).map((k) => (
            <button type="button" key={k} aria-pressed={who === k} className={who === k ? 'on' : ''} onClick={() => setWho(k)}>{k === 'all' ? '전체' : k === 'bot' ? '봇' : '직접'}</button>
          ))}
        </div>
        <button type="button" className="chip link" disabled={busy} onClick={() => void read()}>{busy ? '읽는 중…' : '새로 읽기'}</button>
        <button
          type="button"
          className="chip link"
          disabled={!rows.length}
          onClick={() =>
            void window.api
              .saveText(`통합내역_${day}${net ? '_제세금포함' : ''}.csv`, unifiedCsv(rows, states, net))
              .then((r) => setCsvMsg(r.ok ? `저장했습니다: ${r.path}` : r.canceled ? '' : `저장하지 못했습니다: ${r.error || '오류'}`))
          }
        >
          CSV 내보내기
        </button>
        {code && <button type="button" className="chip link" onClick={() => setCode('')}>{code} 만 보는 중 · 전체 보기</button>}
        <span className="muted small">
          {data ? `계좌 체결 ${fmtKstTime(data.at)} 기준${live ? ' · 1분마다 갱신' : ''}` : ''}
          {csvMsg ? ` · ${csvMsg}` : ''}
        </span>
        {err?.day === day && <span className="badge-warn">{err.text}</span>}
        {data && !snap?.orderBook?.read && <span className="badge-warn">봇 로그를 읽지 못해 주문 주체를 나눌 수 없습니다</span>}
        {data && live && !data.held && <span className="badge-warn">잔고를 읽지 못해 원가는 추정값입니다</span>}
        {cursor !== null && <span className="muted small">재생 시각까지의 주문만 보여 줍니다</span>}
      </div>
      {u && (
        <>
          <div className="strat-bar" aria-label="매도 손익 요약">
            {SALE_KINDS.filter((k) => k !== 'unsure' || u.sums[k].n > 0).map((k) => {
              const s = u.sums[k];
              return (
                <span key={k} className="small" title={k === 'unsure' ? '내 주식과 봇 주식을 한 주문으로 팔았거나 봇 기록이 없어 누구 몫인지 정할 수 없는 매도입니다' : s.unknown ? `전일 보유분이 섞여 원가를 알 수 없는 매도 ${s.unknown}건은 손익에서 뺐습니다` : undefined}>
                  <span className="muted">{SALE_KIND_KO[k]} {s.n}건 </span>
                  <strong className={pnlClass(s.n > s.unknown ? s.pnl : undefined)}>{s.n > s.unknown ? fmtKrw(s.pnl) : '—'}</strong>
                </span>
              );
            })}
            <span className="small">
              <span className="muted">합계 </span>
              <strong className={pnlClass(total)}>{fmtKrw(total)}</strong>
              {unknown > 0 && <span className="muted"> (원가를 모르는 매도 {unknown}건 제외)</span>}
            </span>
          </div>
          <ColReset cols={symCols} />
          <table {...colTable(symCols, 'grid')}>
            <ColGroup cols={symCols} />
            <thead>
              <ColTr cols={symCols} head>
                <th>종목<ColGrip cols={symCols} i={0} /></th>
                <th>상태<ColGrip cols={symCols} i={1} /></th>
                <th className="num">봇 매수 / 매도<ColGrip cols={symCols} i={2} /></th>
                <th className="num">직접 매수 / 매도<ColGrip cols={symCols} i={3} /></th>
                <th className="num">현재 보유<ColGrip cols={symCols} i={4} /></th>
                <th className="num">봇 몫<ColGrip cols={symCols} i={5} /></th>
                <th className="num">실현 손익{net ? ' (순)' : ''}<ColGrip cols={symCols} i={6} /></th>
              </ColTr>
            </thead>
            <tbody>
              {u.symbols.map((s) => (
                <ColTr cols={symCols} key={s.code} title="클릭하면 아래 목록에서 이 종목만 봅니다" onClick={() => setCode(code === s.code ? '' : s.code)}>
                  <td>{s.code} {s.name}</td>
                  <td title={STATE_TIP[s.state]}><span className={`tag ${STATE_CLASS[s.state]}`}>{s.state}</span></td>
                  <td className="num">{fmtInt(s.botBuy)} / {fmtInt(s.botSell)}</td>
                  <td className="num">{fmtInt(s.handBuy)} / {fmtInt(s.handSell)}{s.unsureQty > 0 ? <small className="muted"> (미확정 {fmtInt(s.unsureQty)})</small> : null}</td>
                  <td className="num">{s.held === undefined ? '—' : fmtInt(s.held)}</td>
                  <td className="num">{fmtInt(s.botShare)}</td>
                  <td className={`num ${pnlClass(s.sells > s.unknown ? s.pnl : undefined)}`}>
                    {!s.sells ? '' : s.sells > s.unknown ? fmtKrw(s.pnl) : '—'}{s.unknown > 0 && s.sells > s.unknown ? ' (일부)' : ''}
                  </td>
                </ColTr>
              ))}
            </tbody>
          </table>
        </>
      )}
      <ColReset cols={cols} />
      <table {...colTable(cols, 'grid')}>
        <ColGroup cols={cols} />
        <thead>
          <ColTr cols={cols} head>
            <th>주문 시각<ColGrip cols={cols} i={0} /></th>
            <th>종목<ColGrip cols={cols} i={1} /></th>
            <th>주체<ColGrip cols={cols} i={2} /></th>
            <th>구분<ColGrip cols={cols} i={3} /></th>
            <th className="num">체결가<ColGrip cols={cols} i={4} /></th>
            <th className="num">수량<ColGrip cols={cols} i={5} /></th>
            <th className="num">금액<ColGrip cols={cols} i={6} /></th>
            <th className="num">손익{net ? ' (순)' : ''}<ColGrip cols={cols} i={7} /></th>
            <th className="num">수익률{net ? ' (순)' : ''}<ColGrip cols={cols} i={8} /></th>
            <th>매도 분류<ColGrip cols={cols} i={9} /></th>
            <th>사유<ColGrip cols={cols} i={10} /></th>
          </ColTr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <ColTr cols={cols} key={r.no} title={`주문번호 ${r.no}`} onClick={() => go(r.code)}>
              <td className="mono">{fmtKstTime(r.ts)}</td>
              <td>{r.code} {r.name}</td>
              <td>
                <span className={`tag ${r.by === 'bot' ? 'strat-vwap' : r.by === 'hand' ? 'strat-edge' : 'strat-rule'}`}>
                  {ORDER_BY_KO[r.by]}{r.by === 'bot' && r.strategy ? ` · ${TRADE_STRATEGY_SHORT[r.strategy]}` : ''}
                </span>
              </td>
              <td className={r.side === 'buy' ? 'gain' : 'loss'}>{r.side === 'buy' ? '매수' : '매도'}</td>
              <td className="num">
                {fmtInt(r.price)}
                {r.cost !== undefined && <><br /><small className="muted">{r.approx ? '≈ ' : ''}원가 {fmtInt(r.cost)}</small></>}
              </td>
              <td className="num">{fmtInt(r.qty)}</td>
              <td className={`num ${r.side === 'buy' ? 'gain' : 'loss'}`}>{fmtInt(r.amount)}</td>
              <td className={`num ${pnlClass(r.pnlKrw)}`} title={r.side === 'sell' && r.pnlKrw === undefined ? '전일 이전에 산 주식이 섞여 원가를 알 수 없습니다' : r.approx ? '전일 보유분이나 다른 단가의 주식이 섞였을 수 있는 추정값입니다' : undefined}>
                {r.side !== 'sell' ? '' : r.pnlKrw === undefined ? '—' : fmtKrw(r.pnlKrw)}
              </td>
              <td className={`num ${pnlClass(r.pnlPct)}`}>{r.side !== 'sell' ? '' : r.pnlPct === undefined ? '—' : fmtPct(r.pnlPct)}</td>
              <td>{r.sale ? SALE_KIND_KO[r.sale] : ''}</td>
              <td className="reason"><span className="mono">{r.reason}</span></td>
            </ColTr>
          ))}
          {!rows.length && (
            <ColTr cols={cols}>
              <td colSpan={11} className="muted center">{busy && !data ? '계좌 체결을 읽는 중…' : data ? '체결된 주문이 없습니다.' : '—'}</td>
            </ColTr>
          )}
        </tbody>
      </table>
    </div>
  );
}
