// Update log
// - [2026-12-16] type=feat (Window type 'balance' 잔고 (user 2026-12-16: holdings only, in a window of their own, with the balance /
//   예수금 / other assets in detail). Top: 총평가 / 예수금 / D+2 예수금 / 매입금액 / 평가금액 / 평가손익 / 보유 종목 전일 대비 /
//   주식 비중 and 전일 총자산 대비; 상세: every other sum KIS's 주식잔고조회 sent (D+1, today's / yesterday's buy and sell amounts,
//   제비용, 순자산, 대출 ...). Below: the holdings with 매입금액 / 평가금액 / 비중 / 전일 대비 too - a header click sorts (high to low,
//   low to high, KIS's order), a row click shows the symbol in the linked windows, [매도] opens the order window's sell form (nothing is
//   sent from here). "실시간" (on by default here, win.opts.liveBal) prices the holdings at their current prices (useLiveBalance), off =
//   KIS's balance as sent (before the open: the previous close). Asked every 10 s while shown, only when the order session is ready
//   (no account / guest: says why and asks nothing))
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useStore, type Win } from '../store';
import { useStore as useBotStore } from '../../../bot/renderer/src/store';
import { breakEvenPrice, feeLabel, tradeCosts } from '../../../bot/shared/fees';
import { MovableHead, useCols, type ColDef } from '../components/MovableHead';
import { useAccountEpoch, useLiveBalance } from '../liveBalance';
import { BALANCE_FIELDS, type Balance, type Holding, type OrderState } from '../../../shared/order';
import { fmtInt, fmtPct, upDown } from '../lib';

type BCol = 'name' | 'qty' | 'sellable' | 'avg' | 'price' | 'chg' | 'cost' | 'value' | 'pnl' | 'pct' | 'weight' | 'act';
const BAL_ORDER: BCol[] = ['name', 'qty', 'sellable', 'avg', 'price', 'chg', 'cost', 'value', 'pnl', 'pct', 'weight', 'act'];
type SortKey = Exclude<BCol, 'act'>;
const POLL_MS = 10_000;

const sessOf = (s: OrderState) => `${s.mode || ''}|${s.env || ''}|${s.account || ''}`;
const hm = (t: number) => (t ? new Date(t + 9 * 3600000).toISOString().slice(11, 19) : '-');

export function BalanceWindow({ win }: { win: Win }) {
  const mode = useStore((s) => s.auth?.mode);
  const env = useStore((s) => s.auth?.env);
  const setOpts = useStore((s) => s.setOpts);
  const setCodeAll = useStore((s) => s.setCodeAll);
  const openOrder = useStore((s) => s.openOrder);
  const net = useBotStore((s) => s.feesIncluded);
  const setNet = useBotStore((s) => s.setFeesIncluded);
  const liveOn = win.opts.liveBal !== false;
  const showDetail = win.opts.detail !== false;

  const [st, setSt] = useState<OrderState | null>(null);
  // (Codex review) the balance is kept with the session it was asked in (mode | server | account) and shown only while that is the
  // session now - another account's holdings are never shown under this one, nor after the account was removed
  const [data, setData] = useState<{ sess: string; bal: Balance; at: number } | null>(null);
  const [err, setErr] = useState('');
  const seq = useRef(0);
  const ready = !!st?.ready;
  // the account number shown is masked: an account change in the order window (event) is part of the session too
  const epoch = useAccountEpoch();
  const sess = st ? `${sessOf(st)}|${epoch}` : '';
  const bal = ready && data && data.sess === sess ? data.bal : null;
  const at = bal ? data!.at : 0;
  /** one inquiry: the session, then (when ready) the balance; only the newest inquiry counts */
  const epochNow = useRef(epoch);
  epochNow.current = epoch;
  const load = useCallback(async () => {
    const n = ++seq.current;
    const ep = epochNow.current;
    try {
      const s = await window.hts.orderState();
      if (n !== seq.current) return;
      setSt(s);
      if (!s.ready) {
        setData(null);
        setErr('');
        return;
      }
      const b = await window.hts.orderBalance();
      if (n !== seq.current || ep !== epochNow.current) return;
      if (b.ok) {
        setData({ sess: `${sessOf(s)}|${ep}`, bal: b.data, at: Date.now() });
        setErr('');
      } else setErr(b.error); // the last answer stays: it is this same session's (an account change starts a new one)
    } catch (e) {
      // (Codex review) a rejected call does not stop the polling (load never throws)
      if (n === seq.current) setErr(String((e as Error)?.message || e));
    }
  }, []);
  // asked while shown, the next one POLL_MS after the previous answer (no overlap); a mode / server change starts over. The session is
  // asked even while not ready (a local call) so an account saved in the order window shows up here
  useEffect(() => {
    setSt(null);
    setData(null);
    setErr('');
    if (win.min) return;
    let alive = true;
    let timer = 0;
    const tick = async () => {
      await load();
      if (alive) timer = window.setTimeout(() => void tick(), POLL_MS);
    };
    void tick();
    return () => {
      alive = false;
      window.clearTimeout(timer);
      seq.current++;
    };
  }, [win.min, mode, env, epoch, load]);

  const lb = useLiveBalance(win.min ? null : bal, liveOn, sess);
  const holds = lb.holdings;
  const pnlOf = useCallback((h: Holding) => (net ? h.pnl - tradeCosts(h.avgPrice, h.price, h.qty) : h.pnl), [net]);
  const pctOf = useCallback((h: Holding) => (net && h.avgPrice > 0 && h.qty > 0 ? (pnlOf(h) / (h.avgPrice * h.qty)) * 100 : h.pnlPct), [net, pnlOf]);
  const avgOf = useCallback((h: Holding) => (net ? Math.round(breakEvenPrice(h.avgPrice)) : h.avgPrice), [net]);

  const sum = useMemo(() => {
    let cost = 0;
    let value = 0;
    let pnl = 0;
    let day = 0;
    let dayBase = 0;
    let dayN = 0;
    for (const h of holds) {
      cost += h.avgPrice * h.qty;
      value += h.price * h.qty;
      pnl += pnlOf(h);
      if (h.change !== undefined) {
        day += h.change * h.qty;
        dayBase += (h.price - h.change) * h.qty;
        dayN++;
      }
    }
    // (Codex review) the % is over the symbols whose 전일 대비 is known; a partial sum says so
    return { cost, value, pnl, pct: cost > 0 ? (pnl / cost) * 100 : 0, day, dayKnown: dayN > 0, dayPct: dayBase > 0 ? (day / dayBase) * 100 : 0, dayN };
  }, [holds, pnlOf]);
  const d = bal?.detail || {};
  const total = lb.total;
  const prevAsset = d.bfdy_tot_asst_evlu_amt;
  const stockPct = total > 0 ? (sum.value / total) * 100 : 0;

  // ---- sorting (opts.sortKey / sortDir; none = KIS's order) ----
  const sortKey = (typeof win.opts.sortKey === 'string' ? win.opts.sortKey : '') as SortKey | '';
  const sortDir = win.opts.sortDir === 'asc' ? 1 : -1;
  const sortVal = useCallback(
    (h: Holding, k: SortKey): number | string => {
      switch (k) {
        case 'name':
          return h.name || h.code;
        case 'qty':
          return h.qty;
        case 'sellable':
          return h.sellable;
        case 'avg':
          return h.avgPrice;
        case 'price':
          return h.price;
        case 'chg':
          return h.changePct ?? -Infinity;
        case 'cost':
          return h.avgPrice * h.qty;
        case 'value':
        case 'weight':
          return h.price * h.qty;
        case 'pnl':
          return pnlOf(h);
        default:
          return pctOf(h);
      }
    },
    [pnlOf, pctOf],
  );
  const rows = useMemo(() => {
    if (!sortKey) return holds;
    return [...holds].sort((a, b) => {
      const x = sortVal(a, sortKey);
      const y = sortVal(b, sortKey);
      // (Codex review) the same direction for names as for numbers (▼ = high to low / 하 -> 가)
      if (typeof x === 'string' || typeof y === 'string') return String(x).localeCompare(String(y), 'ko') * sortDir;
      return (x - y) * sortDir;
    });
  }, [holds, sortKey, sortDir, sortVal]);
  const sortBy = (k: SortKey) => {
    if (sortKey !== k) setOpts(win.id, { sortKey: k, sortDir: 'desc' });
    else if (sortDir < 0) setOpts(win.id, { sortDir: 'asc' });
    else setOpts(win.id, { sortKey: '', sortDir: 'desc' });
  };
  const mark = (k: SortKey) => (sortKey === k ? (sortDir < 0 ? ' ▼' : ' ▲') : '');
  const col = (k: SortKey, label: string, num = true, title?: string): ColDef => ({ label: `${label}${mark(k)}`, name: label, num, title, onClick: () => sortBy(k) });
  const cols: Record<BCol, ColDef> = {
    name: col('name', '종목', false),
    qty: col('qty', '보유'),
    sellable: col('sellable', '매도가능'),
    avg: col('avg', `평균단가${net ? ' (순)' : ''}`),
    price: col('price', '현재가'),
    chg: col('chg', '전일대비', true, '현재가의 전일 대비 등락률'),
    cost: col('cost', '매입금액', true, '증권사 평균단가 x 보유'),
    value: col('value', '평가금액'),
    pnl: col('pnl', `평가손익${net ? ' (순)' : ''}`),
    pct: col('pct', '수익률'),
    weight: col('weight', '비중', true, '총평가 대비 이 종목 평가금액'),
    act: { label: '주문', name: '매도 버튼' },
  };
  const shown = useCols<BCol>(win, 'bcols', BAL_ORDER).shown;

  const detailRows = BALANCE_FIELDS.filter(([k]) => d[k] !== undefined);
  const msgText = !st ? (err ? `주문 세션 확인 실패: ${err} (새로고침으로 다시 시도)` : '주문 세션 확인 중…') : !ready ? st.reason || '잔고를 조회할 수 없습니다' : !bal ? (err ? `잔고 조회 실패: ${err}` : '잔고 불러오는 중…') : '';

  return (
    <div className="bal-win">
      <div className="bal-head">
        <span className="muted">계좌</span> <b>{st?.account || '-'}</b>
        {st?.mode === 'demo' ? <b className="flag">데모</b> : st?.mode === 'kis' ? <b className={`flag${st.env === 'real' ? ' warn' : ''}`}>{st.env === 'real' ? '실전' : '모의'}</b> : null}
        <span className="muted small" title={liveOn && lb.at ? `시세 ${hm(lb.at)}` : undefined}>
          잔고 {hm(at)}
          {liveOn && lb.at ? ` · 시세 ${hm(lb.at)}` : ''}
        </span>
        {err && bal && <span className="down small">{err}</span>}
        <span className="bal-sp" />
        <label className="check" title={`평가손익 · 수익률에서 지금 팔 때의 예상 거래 비용을 뺍니다: ${feeLabel()} (주문 창 잔고 · 보유 현황과 같은 설정)`}>
          <input type="checkbox" checked={net} onChange={(e) => setNet(e.target.checked)} /> 제세금 포함
        </label>
        <label
          className="check"
          title={`켜면 현재가 · 평가금액 · 평가손익 · 수익률 · 총평가를 보유 종목의 지금 시세로 계산합니다 (3초마다, NXT 단독 시간에는 NXT 가격). 끄면 증권사 잔고 그대로 - 장 시작 전에는 전일 종가 기준${lb.error ? ` · 시세 오류: ${lb.error}` : ''}`}
        >
          <input type="checkbox" checked={liveOn} onChange={(e) => setOpts(win.id, { liveBal: e.target.checked })} /> 실시간{liveOn && lb.error ? ' ⚠' : ''}
        </label>
        <label className="check" title="증권사 잔고의 나머지 합계 항목 (D+1 예수금, 금일 매수 · 매도, 순자산 ...)">
          <input type="checkbox" checked={showDetail} onChange={(e) => setOpts(win.id, { detail: e.target.checked })} /> 상세
        </label>
        <button className="mini" onClick={() => void load()}>
          새로고침
        </button>
      </div>
      {bal ? (
        <>
          <div className="bal-cards">
            <div className="bal-card main" title={liveOn ? `증권사 잔고 총평가 ${fmtInt(bal.total)}원` : '증권사 잔고 총평가금액'}>
              <span>총평가</span>
              <b>{fmtInt(total)}원</b>
              {prevAsset !== undefined && prevAsset > 0 && (
                <small className={upDown(Math.sign(total - prevAsset))} title={`전일 총자산 ${fmtInt(prevAsset)}원 대비 (입출금 포함)`}>
                  전일 총자산 대비 {total - prevAsset > 0 ? '+' : ''}
                  {fmtInt(total - prevAsset)} ({fmtPct(((total - prevAsset) / prevAsset) * 100)})
                </small>
              )}
            </div>
            <div className="bal-card">
              <span>예수금</span>
              <b>{fmtInt(bal.cash)}원</b>
              <small className="muted">D+2 {fmtInt(bal.cashD2)}원</small>
            </div>
            <div className="bal-card">
              <span>매입금액</span>
              <b>{fmtInt(sum.cost)}원</b>
              <small className="muted">{holds.length}종목</small>
            </div>
            <div className="bal-card">
              <span>평가금액</span>
              <b>{fmtInt(sum.value)}원</b>
              <small className="muted" title="총평가 대비 주식 평가금액">
                주식 비중 {fmtPct(stockPct).replace('+', '')}
              </small>
            </div>
            <div className="bal-card">
              <span>평가손익{net ? ' (순)' : ''}</span>
              <b className={upDown(Math.sign(sum.pnl))}>{fmtInt(sum.pnl)}원</b>
              <small className={upDown(Math.sign(sum.pnl))}>{sum.cost > 0 ? fmtPct(sum.pct) : '-'}</small>
            </div>
            <div className="bal-card" title={`보유 종목의 (현재가 - 전일 종가) x 보유 합계 - 오늘 산 종목도 전일 종가 기준${sum.dayKnown && sum.dayN < holds.length ? ` (전일 대비를 아는 ${sum.dayN}종목만)` : ''}`}>
              <span>보유 종목 전일 대비{sum.dayKnown && sum.dayN < holds.length ? ` (${sum.dayN}/${holds.length})` : ''}</span>
              <b className={upDown(Math.sign(sum.day))}>{sum.dayKnown ? `${fmtInt(sum.day)}원` : '-'}</b>
              <small className={upDown(Math.sign(sum.day))}>{sum.dayKnown ? fmtPct(sum.dayPct) : ''}</small>
            </div>
          </div>
          {showDetail && detailRows.length > 0 && (
            <div className="bal-detail">
              {detailRows.map(([k, label, tip]) => (
                <span key={k} className="bal-kv" title={tip || undefined}>
                  <span>{label}</span>
                  <b className={k === 'asst_icdc_amt' || k === 'evlu_pfls_smtl_amt' ? upDown(Math.sign(d[k] as number)) : ''}>{fmtInt(d[k] as number)}원</b>
                </span>
              ))}
            </div>
          )}
        </>
      ) : (
        <div className="empty small">{msgText}</div>
      )}
      <div className="q-tab-body">
        <table className="grid q-cols">
          <MovableHead win={win} cols={cols} all={BAL_ORDER} oKey="bcols" wKey="bw" />
          <tbody>
            {rows.map((h, i) => {
              const p = pnlOf(h);
              return (
                <tr key={`${h.code}:${i}`} onClick={() => setCodeAll(h.code)} title="누르면 이 종목을 차트 · 현재가 등 연결된 창에 보여줍니다">
                  {shown.map((k) => {
                    switch (k) {
                      case 'name':
                        return (
                          <td key={k}>
                            {h.name || h.code} <span className="mono muted">{h.code}</span>
                          </td>
                        );
                      case 'qty':
                        return <td key={k} className="num">{fmtInt(h.qty)}</td>;
                      case 'sellable':
                        return <td key={k} className="num">{fmtInt(h.sellable)}</td>;
                      case 'avg':
                        return (
                          <td key={k} className="num" title={net ? `제세금 포함 평균단가 - 이 가격에 팔면 ${feeLabel()} 뒤 손익 0 (증권사 평균단가 ${fmtInt(h.avgPrice)}원)` : undefined}>
                            {fmtInt(avgOf(h))}
                          </td>
                        );
                      case 'price':
                        return <td key={k} className={`num ${upDown(Math.sign(h.change ?? h.price - h.avgPrice))}`}>{fmtInt(h.price)}</td>;
                      case 'chg':
                        return (
                          <td key={k} className={`num ${upDown(Math.sign(h.change ?? 0))}`} title={h.change !== undefined ? `${h.change > 0 ? '+' : ''}${fmtInt(h.change)}원` : undefined}>
                            {h.changePct !== undefined ? fmtPct(h.changePct) : '-'}
                          </td>
                        );
                      case 'cost':
                        return <td key={k} className="num">{fmtInt(h.avgPrice * h.qty)}</td>;
                      case 'value':
                        return <td key={k} className="num">{fmtInt(h.price * h.qty)}</td>;
                      case 'pnl':
                        return <td key={k} className={`num ${upDown(Math.sign(p))}`}>{fmtInt(p)}</td>;
                      case 'pct':
                        return <td key={k} className={`num ${upDown(Math.sign(p))}`}>{fmtPct(pctOf(h))}</td>;
                      case 'weight':
                        return <td key={k} className="num">{total > 0 ? `${((h.price * h.qty * 100) / total).toFixed(1)}%` : '-'}</td>;
                      default:
                        return (
                          <td key={k} className="ord-act">
                            <button
                              className="mini"
                              disabled={!(h.sellable > 0)}
                              title="주문 창에 이 종목의 매도 주문을 현재가로 준비합니다 (전송은 주문 버튼과 확인 창을 거칩니다)"
                              onClick={(e) => (e.stopPropagation(), openOrder(h.code, 'sell', h.price))}
                            >
                              매도
                            </button>
                          </td>
                        );
                    }
                  })}
                </tr>
              );
            })}
            {!holds.length && (
              <tr>
                <td colSpan={shown.length} className="center muted">
                  {bal ? '보유 종목이 없습니다' : msgText}
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
