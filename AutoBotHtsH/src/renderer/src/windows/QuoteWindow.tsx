// Update log
// - [2026-12-08] type=feat (user 2026-12-08) 일별 tab columns move / resize like the trade list (shared MovableHead, opts.dcols /
//   opts.dw, 일자 fits its text by default)
// - [2026-12-08] type=feat (user 2026-12-08) 시가 / 고가 / 저가 / 가중평균가 / 상한가 / 하한가 and every trade price show their change
//   from the previous close; trade list columns can be moved (drag the header) and resized (drag its right edge, double click = default),
//   kept per window (opts.tcols / opts.tw); 시각 is as wide as its text by default; the header row is centred vertically
// - [2026-12-02] type=feat (user 2026-12-02: the 10-level order book was cut when the window opened) the window is made tall enough for
//   the whole order book once (opts.fit, within the work area, default size 540 x 860); a size set by hand is kept, also after a restart
// - [2026-11-26] type=feat (Symbol box in the header as in the chart window (user 2026-11-26) - also on the loading / error screen,
//   so a code without a quote can be changed)
// - [2026-11-26] type=feat (Order book: a click on a price shows 매수 / 매도 buttons on that row (onTrade) - they open the order window
//   on that price (user 2026-11-26); the order window uses the same table with onPick (the price goes straight into its form))
// - [2026-11-24] type=feat (가중평균가 (VWAP, wghn_avrg_stck_prc) row with its distance from the current price (user 2026-11-24))
// - [2026-11-06] type=fix (Trades showed twice (realtime + REST copy): the REST list now comes from 'ticks' (accumulated volume = exact
//   match with realtime) instead of inquire_ccnl, whose strength differs from the realtime CTTR)
// - [2026-11-06] type=fix (Trade list: the cached trades (now up to 30,000 with the tick chart back-fill) and the polled REST list are
//   merged and the newest 100 shown - REST trades newer than the cache were dropped before)
// - [2026-11-06] type=feat (☆ button next to the code: add / remove the symbol in the watchlist groups)
// - [2026-11-06] type=fix (No more blinking: the window kept going blank while the realtime state changed (see hooks.ts useCall); the
//   loading screen is now shown only until the first quote of the code arrives)
// - [2026-11-06] type=feat (Current price window: price / change / rate with KRX sign colours, VI / halt / warning badges, info grid (open
//   high low, upper / lower limit, volume and amount, volume vs previous day, 52-week and yearly high / low, PER PBR EPS BPS, market cap,
//   listed shares, foreign ownership, tick size, pivot points), 10-level order book with remaining-quantity bars, changes and the expected
//   price, tabs: trades (realtime + latest 30 from REST, 체결강도), daily prices (foreign net buying), investors (individual / foreign /
//   institution). Realtime trades + order book over the websocket; REST polling as fallback (3-5 s) when realtime is not connected)

import { useEffect, useMemo, useRef, useState } from 'react';
import { useStore, type Win } from '../store';
import { mergeTrades } from '../../../shared/live';
import { useCall, useOutsideClose, useRealtime, useSymbol } from '../hooks';
import { WatchStar } from './ListWindows';
import { NxtMark } from '../components/NxtTag';
import { SymbolSearch } from '../components/SymbolSearch';
import type { OrderBook, Quote, TradeTick } from '../../../shared/kis';
import type { DailyRow, TicksRes } from '../../../shared/market';
import { InvestorPanel } from '../components/InvestorPanel';
import { arrow, fmtInt, fmtKrwBig, fmtNum, fmtPct, signOf, upDown } from '../lib';

const NO_TRADES: TradeTick[] = [];
/** .q-main max-height (styles.css, 62 %) */
const QMAIN_MAX = 0.62;
const hms = (s?: string) => (s && s.length >= 6 ? `${s.slice(0, 2)}:${s.slice(2, 4)}:${s.slice(4, 6)}` : s || '');
const ymd = (s?: string) => (s && s.length === 8 ? `${s.slice(2, 4)}.${s.slice(4, 6)}.${s.slice(6, 8)}` : s || '');

export function cls(v: number | undefined, base?: number) {
  if (v === undefined || base === undefined || !Number.isFinite(v) || !Number.isFinite(base)) return '';
  return v > base ? 'up' : v < base ? 'down' : '';
}

export function OrderBookView({
  ob,
  price,
  prevClose,
  onPick,
  onTrade,
}: {
  ob: OrderBook;
  price?: number;
  prevClose?: number;
  /** a price click reports the price */
  onPick?: (price: number) => void;
  /** a price click shows 매수 / 매도 on that row; a button reports the side and the price */
  onTrade?: (side: 'buy' | 'sell', price: number) => void;
}) {
  const [sel, setSel] = useState<number | null>(null);
  const ref = useOutsideClose<HTMLTableElement>(sel !== null, () => setSel(null));
  const click = onPick ? (p: number) => onPick(p) : onTrade ? (p: number) => setSel((v) => (v === p ? null : p)) : null;
  const asks = ob.asks.slice(0, 10).reverse();
  const bids = ob.bids.slice(0, 10);
  const max = Math.max(1, ...ob.asks.map((a) => a[1]), ...ob.bids.map((b) => b[1]));
  const pct = (p: number) => (prevClose ? ((p - prevClose) / prevClose) * 100 : undefined);
  const row = (p: number, q: number, d: number, side: 'a' | 'b', key: string) => (
    <tr key={key} className={p === price ? 'cur' : ''}>
      <td className="ob-q ask">
        {side === 'a' && (
          <>
            <i style={{ width: `${(q / max) * 100}%` }} />
            <span>{fmtInt(q)}</span>
          </>
        )}
      </td>
      <td className="ob-d">{side === 'a' && d ? <small className={d > 0 ? 'up' : 'down'}>{d > 0 ? '+' : ''}{fmtInt(d)}</small> : null}</td>
      <td
        className={`ob-p ${cls(p, prevClose)}${click ? ' pick' : ''}${sel === p ? ' sel' : ''}`}
        title={onTrade ? '누르면 매수 / 매도 버튼이 나옵니다' : onPick ? '이 가격으로 주문 가격 입력' : undefined}
        onClick={click ? () => click(p) : undefined}
      >
        {fmtInt(p)}
        {pct(p) !== undefined && <small> {fmtPct(pct(p), 2)}</small>}
        {onTrade && sel === p && (
          <span className="ob-pop" onClick={(e) => e.stopPropagation()}>
            <button className="buy" title={`${fmtInt(p)}원에 매수 주문창 열기`} onClick={() => (setSel(null), onTrade('buy', p))}>
              매수
            </button>
            <button className="sell" title={`${fmtInt(p)}원에 매도 주문창 열기`} onClick={() => (setSel(null), onTrade('sell', p))}>
              매도
            </button>
          </span>
        )}
      </td>
      <td className="ob-d">{side === 'b' && d ? <small className={d > 0 ? 'up' : 'down'}>{d > 0 ? '+' : ''}{fmtInt(d)}</small> : null}</td>
      <td className="ob-q bid">
        {side === 'b' && (
          <>
            <i style={{ width: `${(q / max) * 100}%` }} />
            <span>{fmtInt(q)}</span>
          </>
        )}
      </td>
    </tr>
  );
  return (
    <table className="ob" ref={ref}>
      <tbody>
        {asks.map(([p, q, d], i) => row(p, q, d, 'a', `a${i}`))}
        {bids.map(([p, q, d], i) => row(p, q, d, 'b', `b${i}`))}
        <tr className="ob-total">
          <td className="ob-q ask">{fmtInt(ob.totalAsk)}</td>
          <td />
          <td className="center muted">{ob.expected ? `예상 ${fmtInt(ob.expected.price)}` : '잔량 합계'}</td>
          <td />
          <td className="ob-q bid">{fmtInt(ob.totalBid)}</td>
        </tr>
      </tbody>
    </table>
  );
}

export function QuoteWindow({ win }: { win: Win }) {
  const code = win.code;
  const sym = useSymbol(code);
  const rtOn = useStore((s) => s.auth?.rt.status === 'on');
  useRealtime(code, { trades: true, book: true });
  const rq = useStore((s) => s.rt.quotes[code]);
  const rbook = useStore((s) => s.rt.books[code]);
  const rtrades = useStore((s) => s.rt.trades[code]) || NO_TRADES;
  const q = useCall<Quote>('quote', [code], rtOn ? 30000 : 5000);
  const ob = useCall<OrderBook>('orderbook', [code], rtOn && rbook ? 0 : 3000);
  // newest 30 trades by time (inquire_time_itemconclusion): they carry the accumulated volume, so they match realtime trades exactly
  // (inquire_ccnl's strength differs from the realtime one and its trades showed up twice)
  const tr = useCall<TicksRes>('ticks', [{ code, pages: 1 }], rtOn ? 0 : 5000);
  const [tab, setTab] = useState<'trades' | 'daily' | 'investor'>('trades');

  const base = q.data;
  // realtime fields newer than the REST quote win
  const live = rq && base && rq.at > q.at ? { ...base, ...rq } : base;
  const book = rbook && rbook.at > ob.at ? rbook : ob.data;
  // cached trades (realtime + tick chart back-fill, up to 30,000) and the polled REST list merged, newest 100 shown
  const trades = useMemo(() => mergeTrades(rtrades.slice(0, 100), tr.data?.trades || []).slice(0, 100), [rtrades, tr.data]);
  const s = live ? signOf(live.sign, live.change) : 0;
  const strength = trades.find((t) => t.strength !== undefined)?.strength;

  // [2026-12-02] (user 2026-12-02) fit once per window: tall enough that the 10-level order book and the info grid are not cut
  // (.q-main is at most 62 % of the window), never taller than the work area. Sizes set by hand afterwards are kept (opts.fit)
  const mainRef = useRef<HTMLDivElement | null>(null);
  const ready = !!live && !!book;
  useEffect(() => {
    if (win.opts.fit || win.max || win.min || !ready) return;
    const el = mainRef.current;
    if (!el) return;
    const st = useStore.getState();
    const extra = el.scrollHeight - el.clientHeight;
    if (extra > 0) st.resize(win.id, win.w, Math.min(win.h + Math.ceil(extra / QMAIN_MAX) + 4, Math.max(win.h, st.area.h - win.y)));
    st.setOpts(win.id, { fit: true });
  }, [ready, win.w, win.h, win.max, win.min, win.opts.fit]); // eslint-disable-line react-hooks/exhaustive-deps

  // loading / error screens only before the first quote of this code (later errors keep the last data on screen)
  const setCode = useStore.getState().setCode;
  if (!live)
    return (
      <div className="quote-win">
        <div className="q-head">
          <SymbolSearch compact value={code} onPick={(c) => setCode(win.id, c)} />
        </div>
        <div className="empty">{q.error || '불러오는 중…'}</div>
      </div>
    );
  const prev = live.prevClose;
  const rt = (v?: number) => (prev && v ? <small className="q-rate"> {fmtPct(((v - prev) / prev) * 100)}</small> : null);
  return (
    <div className="quote-win">
      <div className="q-head">
        <div className="q-id">
          <SymbolSearch compact value={code} onPick={(c) => setCode(win.id, c)} />
          <b className="q-name">{sym?.name || live.raw?.hts_kor_isnm || code}</b> <span className="mono muted">{code}</span> {sym?.nxt && <NxtMark />} <WatchStar code={code} />{' '}
          <span className="muted small">
            {live.market} {live.sector}
          </span>
          {live.vi && <b className="flag">VI</b>}
          {live.halted && <b className="flag">거래정지</b>}
          {live.warn && <b className="flag warn">{live.warn}</b>}
        </div>
        <div className={`q-price ${upDown(s)}`}>
          {fmtInt(live.price)}
          <span className="q-chg">
            {arrow(live.sign, live.change)} {fmtInt(Math.abs(live.change))} {fmtPct(live.changePct)}
          </span>
        </div>
      </div>
      <div className="q-main" ref={mainRef}>
        <div className="q-grid">
          <span>시가</span>
          <b className={cls(live.open, prev)}>
            {fmtInt(live.open)}
            {rt(live.open)}
          </b>
          <span>고가</span>
          <b className={cls(live.high, prev)}>
            {fmtInt(live.high)}
            {rt(live.high)}
          </b>
          <span>저가</span>
          <b className={cls(live.low, prev)}>
            {fmtInt(live.low)}
            {rt(live.low)}
          </b>
          <span>전일 종가</span>
          <b>{fmtInt(prev)}</b>
          <span title="가중평균가 (VWAP) - 오늘 체결된 가격을 거래량으로 가중해 평균한 값. 괄호는 현재가가 이보다 얼마나 위/아래인지">가중평균가</span>
          <b className={cls(live.vwap, prev)}>
            {fmtInt(live.vwap)}
            {rt(live.vwap)}
            {live.vwap ? <span className="muted small" title="현재가가 가중평균가보다 얼마나 위/아래인지"> (현재가 {fmtPct(((live.price - live.vwap) / live.vwap) * 100)})</span> : null}
          </b>
          <span>상한가</span>
          <b className="up">
            {fmtInt(live.upper)}
            {rt(live.upper)}
          </b>
          <span>하한가</span>
          <b className="down">
            {fmtInt(live.lower)}
            {rt(live.lower)}
          </b>
          <span>거래량</span>
          <b>{fmtInt(live.volume)}</b>
          <span>거래대금</span>
          <b>{fmtKrwBig(live.amount)}</b>
          <span>전일 대비 거래량</span>
          <b>{fmtNum(live.volRatio)}%</b>
          <span>체결강도</span>
          <b className={strength !== undefined ? (strength >= 100 ? 'up' : 'down') : ''}>{strength !== undefined ? `${fmtNum(strength)}%` : '-'}</b>
          <span>52주 최고</span>
          <b>{fmtInt(live.w52High)}</b>
          <span>52주 최저</span>
          <b>{fmtInt(live.w52Low)}</b>
          <span>연중 최고 / 최저</span>
          <b>
            {fmtInt(live.yearHigh)} / {fmtInt(live.yearLow)}
          </b>
          <span>PER / PBR</span>
          <b>
            {fmtNum(live.per)} / {fmtNum(live.pbr)}
          </b>
          <span>EPS / BPS</span>
          <b>
            {fmtInt(live.eps)} / {fmtInt(live.bps)}
          </b>
          <span>시가총액</span>
          <b>{live.marketCapEok !== undefined ? fmtKrwBig(live.marketCapEok * 1e8) : '-'}</b>
          <span>상장주식수</span>
          <b>{fmtInt(live.listed)}</b>
          <span>외국인 소진율</span>
          <b>{fmtNum(live.foreignRate)}%</b>
          <span>호가단위</span>
          <b>{fmtInt(live.tickUnit)}</b>
          {live.pivot?.p ? (
            <>
              <span title="피봇: 2차저항 / 1차저항 / 피봇 / 1차지지 / 2차지지">피봇</span>
              <b className="small">
                {fmtInt(live.pivot.r2)} / {fmtInt(live.pivot.r1)} / <u>{fmtInt(live.pivot.p)}</u> / {fmtInt(live.pivot.s1)} / {fmtInt(live.pivot.s2)}
              </b>
            </>
          ) : null}
        </div>
        <div className="q-book">
          {book ? <OrderBookView ob={book} price={live.price} prevClose={prev} onTrade={(side, p) => useStore.getState().openOrder(code, side, p)} /> : <div className="empty small">{ob.error || '호가 불러오는 중…'}</div>}
        </div>
      </div>
      <div className="q-tabs">
        <span className="seg">
          <button className={tab === 'trades' ? 'on' : ''} onClick={() => setTab('trades')}>
            체결
          </button>
          <button className={tab === 'daily' ? 'on' : ''} onClick={() => setTab('daily')}>
            일별
          </button>
          <button className={tab === 'investor' ? 'on' : ''} onClick={() => setTab('investor')}>
            투자자
          </button>
        </span>
        <span className="muted small">{rtOn ? '실시간' : '주기 조회'}</span>
      </div>
      <div className="q-tab-body">
        {tab === 'trades' && <TradesTable win={win} trades={trades} prev={prev} />}
        {tab === 'daily' && <DailyTab win={win} code={code} />}
        {tab === 'investor' && <InvestorPanel win={win} inTab />}
      </div>
    </div>
  );
}

// [2026-12-08] (user 2026-12-08) trade list columns: drag a header to move the column, drag its right edge to set the width
// (double click there = default). Order and widths are kept per window (opts.tcols / opts.tw). By default 시각 is only as wide as
// its text (th.fit) and the other columns share the rest
type TCol = 'time' | 'price' | 'chg' | 'vol' | 'str';
const TCOLS: Record<TCol, ColDef> = {
  time: { label: '시각' },
  price: { label: '체결가', num: true },
  chg: { label: '대비', num: true },
  vol: { label: '체결량', num: true },
  str: { label: '체결강도', num: true },
};
const TCOL_ORDER: TCol[] = ['time', 'price', 'chg', 'vol', 'str'];

export function colOrder<K extends string>(saved: unknown, all: readonly K[]): K[] {
  const keep = Array.isArray(saved) ? (saved.filter((k, i) => all.includes(k as K) && saved.indexOf(k) === i) as K[]) : [];
  return [...keep, ...all.filter((k) => !keep.includes(k))];
}

export function moveCol<K>(order: K[], from: K, to: K): K[] {
  if (from === to) return order;
  const out = order.filter((k) => k !== from);
  const at = out.indexOf(to);
  // dropping on a column to the right puts it after that column, to the left before it
  out.splice(order.indexOf(from) < order.indexOf(to) ? at + 1 : at, 0, from);
  return out;
}

type ColDef = { label: string; num?: boolean };

/** a table header whose columns move (drag a header) and resize (drag its right edge, double click = default). Order and widths
 *  are kept in the window's opts under oKey / wKey; the fit column is only as wide as its text until a width is set */
function MovableHead<K extends string>({ win, cols, order, oKey, wKey, fit }: { win: Win; cols: Record<K, ColDef>; order: K[]; oKey: string; wKey: string; fit?: K }) {
  const saved = (win.opts[wKey] || {}) as Partial<Record<K, number>>;
  const [drag, setDrag] = useState<{ key: K; w: number } | null>(null);
  const [over, setOver] = useState<K | null>(null);
  const width = (k: K) => (drag?.key === k ? drag.w : saved[k]);
  const setOpts = useStore.getState().setOpts;
  const mime = `text/x-qcol-${oKey}`;

  const startResize = (e: React.MouseEvent, k: K) => {
    e.preventDefault();
    e.stopPropagation();
    const th = (e.currentTarget as HTMLElement).parentElement as HTMLElement;
    const x0 = e.clientX;
    const w0 = th.getBoundingClientRect().width;
    let w = w0;
    const move = (ev: MouseEvent) => {
      w = Math.max(36, Math.round(w0 + ev.clientX - x0));
      setDrag({ key: k, w });
    };
    const up = () => {
      window.removeEventListener('mousemove', move);
      window.removeEventListener('mouseup', up);
      setDrag(null);
      if (w !== w0) setOpts(win.id, { [wKey]: { ...saved, [k]: w } });
    };
    window.addEventListener('mousemove', move);
    window.addEventListener('mouseup', up);
  };
  const resetWidth = (k: K) => {
    const next = { ...saved };
    delete next[k];
    setOpts(win.id, { [wKey]: next });
  };

  return (
    <thead>
      <tr>
        {order.map((k) => {
          const w = width(k);
          return (
            <th
              key={k}
              className={`${cols[k].num ? 'num' : ''}${k === fit && w === undefined ? ' fit' : ''}${over === k ? ' col-drop' : ''}`}
              style={w !== undefined ? { width: w, minWidth: w } : undefined}
              draggable
              title="끌어서 칼럼 이동 · 오른쪽 경계를 끌어 넓이 조절 (두 번 누르면 기본 넓이)"
              onDragStart={(e) => {
                e.dataTransfer.setData(mime, k);
                e.dataTransfer.effectAllowed = 'move';
              }}
              onDragOver={(e) => {
                if (!e.dataTransfer.types.includes(mime)) return;
                e.preventDefault();
                setOver(k);
              }}
              onDragLeave={() => setOver((v) => (v === k ? null : v))}
              onDrop={(e) => {
                e.preventDefault();
                setOver(null);
                const from = e.dataTransfer.getData(mime) as K;
                if (cols[from]) setOpts(win.id, { [oKey]: moveCol(order, from, k) });
              }}
              onDragEnd={() => setOver(null)}
            >
              {cols[k].label}
              <span className="col-resize" onMouseDown={(e) => startResize(e, k)} onDoubleClick={() => resetWidth(k)} />
            </th>
          );
        })}
      </tr>
    </thead>
  );
}

function TradesTable({ win, trades, prev }: { win: Win; trades: TradeTick[]; prev?: number }) {
  const order = colOrder<TCol>(win.opts.tcols, TCOL_ORDER);
  const cell = (k: TCol, t: TradeTick) => {
    switch (k) {
      case 'time':
        return <td key={k} className="mono">{hms(t.time)}</td>;
      case 'price': {
        const r = prev ? ((t.price - prev) / prev) * 100 : undefined;
        return (
          <td key={k} className={`num ${cls(t.price, prev)}`}>
            {fmtInt(t.price)}
            {r !== undefined && <small className="q-rate"> {fmtPct(r)}</small>}
          </td>
        );
      }
      case 'chg':
        return <td key={k} className={`num ${upDown(Math.sign(t.change))}`}>{fmtInt(t.change)}</td>;
      case 'vol':
        return <td key={k} className={`num ${t.side === 1 ? 'up' : t.side === 5 ? 'down' : ''}`}>{fmtInt(t.volume)}</td>;
      case 'str':
        return <td key={k} className="num">{t.strength !== undefined ? fmtNum(t.strength) : ''}</td>;
    }
  };
  return (
    <table className="grid q-cols">
      <MovableHead win={win} cols={TCOLS} order={order} oKey="tcols" wKey="tw" fit="time" />
      <tbody>
        {trades.map((t, i) => (
          <tr key={i}>{order.map((k) => cell(k, t))}</tr>
        ))}
      </tbody>
    </table>
  );
}

// [2026-12-08] (user 2026-12-08) 일별 columns move / resize like the trade list (opts.dcols / opts.dw); 일자 fits its text by default
type DCol = 'date' | 'close' | 'chg' | 'pct' | 'vol' | 'fnet' | 'frate';
const DCOLS: Record<DCol, ColDef> = {
  date: { label: '일자' },
  close: { label: '종가', num: true },
  chg: { label: '대비', num: true },
  pct: { label: '등락률', num: true },
  vol: { label: '거래량', num: true },
  fnet: { label: '외국인 순매수', num: true },
  frate: { label: '외인 소진율', num: true },
};
const DCOL_ORDER: DCol[] = ['date', 'close', 'chg', 'pct', 'vol', 'fnet', 'frate'];

function DailyTab({ win, code }: { win: Win; code: string }) {
  const d = useCall<DailyRow[]>('daily', [code], 60000);
  if (d.error) return <div className="empty small">{d.error}</div>;
  const order = colOrder<DCol>(win.opts.dcols, DCOL_ORDER);
  const cell = (k: DCol, r: DailyRow) => {
    const ud = upDown(Math.sign(r.change));
    switch (k) {
      case 'date':
        return <td key={k} className="mono">{ymd(r.date)}</td>;
      case 'close':
        return <td key={k} className={`num ${ud}`}>{fmtInt(r.close)}</td>;
      case 'chg':
        return <td key={k} className={`num ${ud}`}>{fmtInt(r.change)}</td>;
      case 'pct':
        return <td key={k} className={`num ${ud}`}>{fmtPct(r.changePct)}</td>;
      case 'vol':
        return <td key={k} className="num">{fmtInt(r.volume)}</td>;
      case 'fnet':
        return <td key={k} className={`num ${upDown(Math.sign(r.foreignNet || 0))}`}>{fmtInt(r.foreignNet)}</td>;
      case 'frate':
        return <td key={k} className="num">{fmtNum(r.foreignRate)}%</td>;
    }
  };
  return (
    <table className="grid q-cols">
      <MovableHead win={win} cols={DCOLS} order={order} oKey="dcols" wKey="dw" fit="date" />
      <tbody>
        {(d.data || []).map((r) => (
          <tr key={r.date}>{order.map((k) => cell(k, r))}</tr>
        ))}
      </tbody>
    </table>
  );
}
