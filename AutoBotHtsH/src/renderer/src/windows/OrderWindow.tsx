// Update log
// - [2026-12-16] type=feat (user 2026-12-16: 잔고 showed the previous close before the open) 잔고 "실시간" checkbox (win.opts.liveBal,
//   off by default): 현재가 / 평가금액 / 평가손익 / 수익률 / 총평가 at the held symbols' current prices (useLiveBalance - multi-price
//   every 3 s, NXT in the NXT-only hours); off shows KIS's balance as before. The sell form's 보유 / 매도가능 stay KIS's
// - [2026-12-15] type=feat (user 2026-12-15) "제세금 포함" on: 평균단가 of the 잔고 rows and the sell form is the average with the
//   costs in (bot/shared/fees breakEvenPrice - selling at it nets 0), the KIS average stays in the tooltip
// - [2026-12-08] type=feat (user 2026-12-08) order book and the 체결 / 잔고 / 미체결 lists: columns move / resize / hide (MovableHead)
// - [2026-12-01] type=feat (user 2026-12-01: 잔고 rows too) a holding's row goes to its symbol on the sell side (the [매도] button of
//   the row also fills the current price, as before)
// - [2026-12-01] type=feat (user 2026-12-01: a 미체결 row goes to its order): clicking an open order's row switches the window (and
//   the linked windows, setCodeAll) to its symbol and its side; 정정 of another symbol's order switches first, then starts the
//   revise (pendingEdit - a new symbol used to empty the revise); rows of the shown symbol are marked. Nothing is sent by a click
// - [2026-11-28] type=fix (Codex review, v1.1.21_003): nothing of another symbol / account stays in the form - the asked price (order
//   book click) is used once, for its own symbol (opts.pcode), while fresh; the first quote does not replace a price the user set or
//   a revise price; the buyable amount is kept with what it was asked for (mode / env / session / symbol / type / price) and only
//   the newest inquiry counts; balance / open orders / quantity are cleared on a mode, server or account change; while another
//   symbol's order is revised the shown book / quote are not used for its price, and the price returns to this symbol's afterwards)
// - [2026-11-26] type=feat (잔고: "제세금 포함" checkbox, the same switch as the bot's 보유 현황 / 매매 결과 (store feesIncluded, user
//   2026-11-26) - 평가손익 / 수익률 of the rows, the total and the form's 평가손익 minus the estimated commission x 2 + sell tax (bot/shared/fees))
// - [2026-11-26] type=feat (Symbol box in the header, the same as every other symbol window (user 2026-11-26))
// - [2026-11-26] type=feat (Order window 주문 (user 2026-11-26): opened from the current price window (click a price of the order book ->
//   매수 / 매도) or the toolbar. Left: the order book (a click puts that price into the form). Right: 매수 / 매도, 지정가 / 시장가,
//   price and quantity with tick / share steppers and 10 / 25 / 50 / 100 % of the possible quantity, order amount, 예수금 / 주문가능금액
//   / 매수가능수량 (buy) or 보유 / 매도가능수량 / 평균단가 (sell). Below: the open orders with 정정 (new price for the rest) and 취소.
//   The main process asks for a confirmation of every order in a native dialog; nothing is sent from here without it. No account
//   saved / guest mode / logged out: the form says why and sends nothing)
// - [2026-11-26] type=feat (잔고 tab beside 미체결 (user 2026-11-26): every holding - 보유 / 매도가능 / 평균단가 / 현재가 / 평가금액 /
//   평가손익 / 수익률 - with the account's 총평가 and summed 평가손익; a row click shows that symbol, 매도 prepares a sell at the current
//   price (nothing is sent before the order button and its confirmation). The tab shown is kept in win.opts.tab)
// - [2026-11-26] type=feat (체결 tab (user 2026-11-26): today's filled orders of the account - 주문시각 / 종목 / 구분 / 체결가(평균) /
//   체결량 / 체결금액 / 주문가 / 주문량 with the day's buy and sell amounts; asked only while the tab is shown. The bot's orders of the
//   same account are in it too)

import { MovableHead, useCols, type ColDef } from '../components/MovableHead';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useStore, type Win } from '../store';
import { useCall, useRealtime, useSymbol } from '../hooks';
import { announceAccountChange, useAccountEpoch, useLiveBalance } from '../liveBalance';
import { OrderBookView } from './QuoteWindow';
import { NxtMark } from '../components/NxtTag';
import { useStore as useBotStore } from '../../../bot/renderer/src/store';
import { peek as peekBot, put as putBot } from '../../../bot/renderer/src/dataCache';
import type { HoldingsDoc } from '../../../bot/shared/control';
import { fillsRowsCsv } from '../../../bot/shared/csvExport';
import { breakEvenPrice, feeLabel, tradeCosts } from '../../../bot/shared/fees';
import { SymbolSearch } from '../components/SymbolSearch';
import type { OrderBook, Quote } from '../../../shared/kis';
import { ORDER_TYPE_KO, orderNeedsPrice, orderProblem, reviseProblem, stepPrice, tickSize, type Balance, type Buyable, type Fill, type OpenOrder, type OrderSide, type OrderState, type OrderType } from '../../../shared/order';
import { arrow, fmtInt, fmtPct, signOf, upDown } from '../lib';

const digits = (s: string) => s.replace(/[^\d]/g, '');
const toNum = (s: string) => (s === '' ? 0 : Number(s));
const hms = (s: string) => (s.length >= 6 ? `${s.slice(0, 2)}:${s.slice(2, 4)}:${s.slice(4, 6)}` : s);
const PCTS = [10, 25, 50, 100];

/** window id -> the asked-price request (opts.at) already used; outside the component because a minimized window is unmounted */
const askedDone = new Map<string, number>();

// [2026-12-08] (user 2026-12-08) 체결 / 잔고 / 미체결 columns move / resize / hide (opts.fcols / hcols / ocols, widths fw / hw / ow)
type FCol = 'time' | 'name' | 'side' | 'price' | 'qty' | 'amount' | 'oprice' | 'oqty';
const FILL_ORDER: FCol[] = ['time', 'name', 'side', 'price', 'qty', 'amount', 'oprice', 'oqty'];
const FILL_COLS: Record<FCol, ColDef> = {
  time: { label: '주문시각', title: '주문 시각 (한 주문의 체결은 합쳐서 한 줄)' },
  name: { label: '종목' },
  side: { label: '구분' },
  price: { label: '체결가', num: true },
  qty: { label: '체결량', num: true },
  amount: { label: '체결금액', num: true },
  oprice: { label: '주문가', num: true },
  oqty: { label: '주문량', num: true },
};
type HCol = 'name' | 'qty' | 'sellable' | 'avg' | 'price' | 'value' | 'pnl' | 'pct' | 'act';
const HOLD_ORDER: HCol[] = ['name', 'qty', 'sellable', 'avg', 'price', 'value', 'pnl', 'pct', 'act'];
type OpCol = 'time' | 'name' | 'side' | 'price' | 'qty' | 'remain' | 'act';
const OPEN_ORDER: OpCol[] = ['time', 'name', 'side', 'price', 'qty', 'remain', 'act'];
const OPEN_COLS: Record<OpCol, ColDef> = {
  time: { label: '시각' },
  name: { label: '종목' },
  side: { label: '구분' },
  price: { label: '주문가', num: true },
  qty: { label: '주문', num: true },
  remain: { label: '미체결', num: true },
  act: { label: '정정 / 취소', name: '정정 / 취소 버튼' },
};

export function OrderWindow({ win }: { win: Win }) {
  const code = win.code;
  const sym = useSymbol(code);
  const mode = useStore((s) => s.auth?.mode);
  const env = useStore((s) => s.auth?.env);
  const rtOn = useStore((s) => s.auth?.rt.status === 'on');
  const setOpts = useStore((s) => s.setOpts);
  const setCode = useStore((s) => s.setCode);
  // [2026-11-29] a symbol picked in the fills / holdings lists is shown by every symbol window (user)
  const setCodeAll = useStore((s) => s.setCodeAll);
  const openOrder = useStore((s) => s.openOrder);
  type Tab = 'open' | 'fills' | 'hold';
  const tab: Tab = win.opts.tab === 'hold' ? 'hold' : win.opts.tab === 'fills' ? 'fills' : 'open';
  const setTab = (t: Tab) => setOpts(win.id, { tab: t });
  useRealtime(code, { trades: true, book: true });
  const rq = useStore((s) => s.rt.quotes[code]);
  const rbook = useStore((s) => s.rt.books[code]);
  const q = useCall<Quote>('quote', [code], rtOn ? 30000 : 5000);
  const ob = useCall<OrderBook>('orderbook', [code], rtOn && rbook ? 0 : 3000);
  const live = rq && q.data && rq.at > q.at ? { ...q.data, ...rq } : q.data;
  const book = rbook && rbook.at > ob.at ? rbook : ob.data;

  const side: OrderSide = win.opts.side === 'sell' ? 'sell' : 'buy';
  const [type, setType] = useState<OrderType>('limit');
  const [price, setPrice] = useState('');
  const [qty, setQty] = useState('');
  const [st, setSt] = useState<OrderState | null>(null);
  // [2026-12-01] the exchange of a new order of this symbol now (KRX / NXT pre / after-market) - asked again every 30 s (the hour moves)
  const [venue, setVenue] = useState<{ code: string; venue: 'KRX' | 'NXT'; label: string } | null>(null);
  useEffect(() => {
    if (!code || !window.hts.orderVenue) return;
    let alive = true;
    const ask = () =>
      void window.hts.orderVenue(code).then((r) => {
        if (alive && r.ok) setVenue({ code, ...r.data });
      });
    ask();
    const t = setInterval(ask, 30_000);
    return () => {
      alive = false;
      clearInterval(t);
    };
  }, [code, st?.mode, st?.env]);
  const [bal, setBal] = useState<Balance | null>(null);
  // [2026-11-28] (Codex review) the buyable amount is kept with what it was asked for (symbol / type / price): a late answer for
  // the previous symbol is not used for the next one (the % buttons filled the quantity from it)
  const [buyableRes, setBuyableRes] = useState<{ key: string; data: Buyable | null } | null>(null);
  const [open, setOpen] = useState<OpenOrder[]>([]);
  const [fills, setFills] = useState<Fill[] | null>(null);
  const [loadErr, setLoadErr] = useState('');
  const [msg, setMsg] = useState<{ ok: boolean; text: string } | null>(null);
  const [busy, setBusy] = useState(false);
  /** the open order being revised (the form then sets its new price) */
  const [edit, setEdit] = useState<OpenOrder | null>(null);
  const [acctText, setAcctText] = useState('');
  const [acctOpen, setAcctOpen] = useState(false);

  // [2026-12-12] #4 bot position conflict check (read shared holdings cache / poll every 30s when bot is connected)
  const botConn = useBotStore((s) => s.status.conn);
  const botSnapPos = useBotStore((s) => s.snapshot?.symbols.find((x) => x.code === code)?.position);
  const [botHoldings, setBotHoldings] = useState<HoldingsDoc | null>(() => peekBot<HoldingsDoc>('positions:holdings') || null);
  useEffect(() => {
    if (win.min || botConn !== 'connected' || !window.api?.ctlHoldings) return;
    let alive = true;
    const loadBotHoldings = async () => {
      try {
        const r = await window.api.ctlHoldings();
        if (alive && r.ok && r.data) setBotHoldings(putBot('positions:holdings', r.data));
      } catch {
        /* non-fatal */
      }
    };
    void loadBotHoldings();
    const id = window.setInterval(() => void loadBotHoldings(), 30_000);
    return () => {
      alive = false;
      window.clearInterval(id);
    };
  }, [win.min, botConn]);

  const botConflict = useMemo(() => {
    if (edit || !code) return null;
    const row = botHoldings?.available ? botHoldings.holdings.find((h) => h.code === code) : undefined;
    const botQty = row?.bot_qty ?? botSnapPos?.qty ?? 0;
    const manualQty = row?.manual_qty ?? 0;
    if (botQty <= 0) return null;
    const scope = botHoldings?.auto_sell_scope;
    const scopeKo = scope === 'all' ? '전체 자동매도' : scope === 'bot' ? '봇 매수분만 자동매도' : '봇 보유';
    if (side === 'sell') {
      const qn = toNum(qty);
      const part = manualQty > 0 ? `봇 ${fmtInt(botQty)}주 · 직접 ${fmtInt(manualQty)}주` : `봇 ${fmtInt(botQty)}주`;
      const warnOver = qn > manualQty && (manualQty > 0 ? ` · 직접 수량(${fmtInt(manualQty)}주) 초과` : '');
      return {
        tone: scope === 'all' || qn > manualQty ? 'warn' : 'info',
        text: `봇 충돌 주의: ${part} (${scopeKo})${warnOver}`,
      };
    }
    return {
      tone: 'info',
      text: `봇이 ${fmtInt(botQty)}주 보유 중 — 수동 추가 매수 시 평단이 합산됩니다`,
    };
  }, [edit, code, botHoldings, botSnapPos, side, qty]);

  const ready = !!st?.ready;
  const priceNum = toNum(price);
  const qtyNum = toNum(qty);
  const [sess, setSess] = useState(0);
  useEffect(() => setSess((n) => n + 1), [st]);
  const buyKey = `${mode}|${env}|${sess}|${code}|${type}|${!orderNeedsPrice(type) ? 0 : priceNum}`;
  const buyGen = useRef(0);
  const buyKeyNow = useRef(buyKey);
  buyKeyNow.current = buyKey;
  const buyable = buyableRes && buyableRes.key === buyKey ? buyableRes.data : null;

  const acctGen = useRef(0);
  // ---- the session: can this window order at all ----
  useEffect(() => {
    let alive = true;
    setSt(null); // the state of the previous mode / server is not used while the new one is asked
    acctGen.current++;
    setBal(null);
    setOpen([]);
    setFills(null);
    setEdit(null);
    setQty(''); // a quantity filled from the previous account's amounts
    void window.hts.orderState().then((s) => alive && setSt(s));
    return () => {
      alive = false;
    };
  }, [mode, env]);

  // ---- a new symbol: empty form; the price asked for by the opener (order book click), else the current price ----
  const priced = useRef('');
  /** [2026-12-01] 정정 of an open order of another symbol: started once the window shows that symbol (a new symbol empties the form) */
  const pendingEdit = useRef<OpenOrder | null>(null);
  useEffect(() => {
    setQty('');
    setEdit(null);
    setMsg(null);
    setBuyableRes(null);
    priced.current = '';
    setPrice('');
    const pe = pendingEdit.current;
    pendingEdit.current = null;
    if (pe && pe.code === code) {
      setEdit(pe);
      setType('limit');
      priced.current = code;
      setPrice(String(pe.price));
    }
  }, [code]);
  const askedAt = Number(win.opts.at) || 0;
  const askedKeep = useRef(0);
  useEffect(() => {
    const p = Number(win.opts.price);
    // once per request, and only a request of the last seconds: one kept in a saved layout, or met again after the window
    // showed another symbol in between, is not a price the user is asking for now (Codex review 2026-11-28)
    if (!askedAt || askedDone.get(win.id) === askedAt) return;
    askedDone.set(win.id, askedAt);
    if (Date.now() - askedAt > 10_000) return;
    // the asked price belongs to the symbol it was asked for (pcode); another symbol shown in this window later does not get it
    if (p > 0 && win.opts.pcode === code) {
      askedKeep.current = Date.now(); // this price stays when the revise it ends was another symbol's
      setPrice(String(p));
      setType('limit');
      setEdit(null);
      priced.current = code;
    }
  }, [askedAt, code]); // eslint-disable-line react-hooks/exhaustive-deps
  // a revise of another symbol's order has ended: its price is not this symbol's price - back to the current price
  const prevEdit = useRef<OpenOrder | null>(null);
  useEffect(() => {
    const was = prevEdit.current;
    prevEdit.current = edit;
    const keep = Date.now() - askedKeep.current < 1000; // an asked price was set in this very update
    if (was && !edit && was.code !== code && !keep) {
      priced.current = '';
      setPrice('');
    }
  }, [edit]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    if (!edit && priced.current !== code && live?.price) {
      priced.current = code;
      setPrice(String(live.price));
    }
  }, [code, live?.price, edit]);

  // ---- account data: balance / open orders polled while the window is shown, the buyable amount on every price change ----
  // [2026-12-16] (Codex review) + the account-change count: the account number is masked, two accounts can look the same
  const acctEpoch = useAccountEpoch();
  const acctSessionKey = `${mode || ''}|${env || ''}|${st?.account || ''}|${acctEpoch}`;
  const prevOpenRef = useRef<{ key: string; map: Map<string, OpenOrder> } | null>(null);
  const manualCancelRef = useRef(new Set<string>());

  const loadAccount = useCallback(async () => {
    // today's fills only while their tab is shown (one more account call)
    const gen = acctGen.current;
    const [b, o, f] = await Promise.all([window.hts.orderBalance(), window.hts.orderOpen(), tab === 'fills' ? window.hts.orderFills() : null]);
    if (gen !== acctGen.current) return; // asked for the previous mode / server
    if (b.ok) setBal(b.data);
    if (o.ok) {
      setOpen(o.data);
      const nextMap = new Map(o.data.map((x) => [x.no, x]));
      if (!prevOpenRef.current || prevOpenRef.current.key !== acctSessionKey) {
        prevOpenRef.current = { key: acctSessionKey, map: nextMap };
        manualCancelRef.current.clear();
      } else {
        const prevMap = prevOpenRef.current.map;
        const partialFills: OpenOrder[] = [];
        const vanished: OpenOrder[] = [];
        for (const [no, prev] of prevMap) {
          const cur = nextMap.get(no);
          if (cur) {
            if (cur.filled > prev.filled) partialFills.push(cur);
          } else if (!manualCancelRef.current.has(no)) {
            vanished.push(prev);
          }
        }
        let fillLookup = f?.ok ? f.data : null;
        if (vanished.length && !fillLookup) {
          const fr = await window.hts.orderFills().catch(() => null);
          if (gen !== acctGen.current) return; // [2026-12-16] (Codex review) the account changed meanwhile
          if (fr?.ok) {
            fillLookup = fr.data;
            setFills(fr.data);
          }
        }
        const byNo = new Map((fillLookup || []).map((fl) => [fl.no, fl]));
        const notifyFill = (no: string, symCode: string, symName: string, sideOrd: OrderSide, title: string, detail: string) => {
          setMsg({ ok: true, text: `체결 알림: ${title}` });
          void window.hts.botAlertNotify?.({
            id: `limitFill:${no}:${Date.now()}`,
            key: `limitFill:${no}:${sideOrd}:${title}`,
            kind: 'tradeFill',
            at: Date.now(),
            code: symCode,
            title,
            detail,
            severity: 'info',
          });
        };
        for (const cur of partialFills) {
          const sideLabel = cur.side === 'buy' ? '매수' : '매도';
          notifyFill(
            `${cur.no}:${cur.filled}`,
            cur.code,
            cur.name,
            cur.side,
            `${cur.name || cur.code} ${sideLabel} 부분체결 ${fmtInt(cur.filled)}/${fmtInt(cur.qty)}주`,
            `${fmtInt(cur.price)}원 지정가 · 잔여 ${fmtInt(cur.remain)}주`,
          );
        }
        for (const old of vanished) {
          const matched = byNo.get(old.no);
          if (!matched && fillLookup) continue; // cancelled outside this form
          const sideLabel = old.side === 'buy' ? '매수' : '매도';
          const fillPx = matched?.price || old.price;
          const fillQty = matched?.qty || old.qty;
          notifyFill(
            old.no,
            old.code,
            old.name,
            old.side,
            `${old.name || old.code} ${sideLabel} 전량체결 ${fmtInt(fillQty)}주`,
            `체결가 ${fmtInt(fillPx)}원 (주문 ${old.no})`,
          );
        }
        for (const no of Array.from(manualCancelRef.current)) {
          if (!nextMap.has(no)) manualCancelRef.current.delete(no);
        }
        prevOpenRef.current = { key: acctSessionKey, map: nextMap };
      }
    }
    if (f?.ok) setFills(f.data);
    setLoadErr(b.ok ? (o.ok ? (f && !f.ok ? f.error : '') : o.error) : b.error);
  }, [tab, acctSessionKey]);
  useEffect(() => {
    if (!ready || win.min) return;
    void loadAccount();
    const id = window.setInterval(() => void loadAccount(), 5000);
    return () => window.clearInterval(id);
  }, [ready, win.min, loadAccount, st?.account]);
  const loadBuyable = useCallback(async () => {
    if (buyKey !== buyKeyNow.current) return;
    const gen = ++buyGen.current;
    const r = await window.hts.orderBuyable(code, type, !orderNeedsPrice(type) ? 0 : priceNum);
    if (gen === buyGen.current) setBuyableRes({ key: buyKey, data: r.ok ? r.data : null });
  }, [code, type, priceNum, buyKey]);
  useEffect(() => {
    if (!ready || side !== 'buy' || (orderNeedsPrice(type) && !(priceNum > 0))) return;
    const id = window.setTimeout(() => void loadBuyable(), 400);
    return () => window.clearTimeout(id);
  }, [ready, side, type, priceNum, loadBuyable]);

  const loadBuyableNow = useRef(loadBuyable);
  loadBuyableNow.current = loadBuyable;
  const holding = useMemo(() => bal?.holdings.find((h) => h.code === code) || null, [bal, code]);
  // [2026-12-08] (user 2026-12-08) the holdings' 현재가 is coloured by 전일 대비: the previous close from each holding's quote (read
  //   again with every balance refresh); KIS's balance 전일대비 (h.change) when no quote came back, then the old average price compare
  const [prevClose, setPrevClose] = useState<Record<string, number>>({});
  const dayChange = (h: { code: string; price: number; change?: number }): number | undefined => (prevClose[h.code] ? h.price - prevClose[h.code] : h.change);
  const holdCodes = (bal?.holdings || []).map((h) => h.code).join(',');
  useEffect(() => {
    if (!holdCodes) return;
    let alive = true;
    void (async () => {
      const out: Record<string, number> = {};
      for (const c of holdCodes.split(',')) {
        const r = await window.hts.call<Quote>('quote', c);
        if (r.ok && r.data && r.data.price > 0) out[c] = r.data.price - r.data.change;
      }
      if (alive) setPrevClose((o) => ({ ...o, ...out }));
    })();
    return () => void (alive = false);
  }, [holdCodes, bal]);
  // [2026-11-26] "제세금 포함": KIS's 평가손익 minus the estimated costs of selling the holding now (shared with the bot's 보유 현황)
  const net = useBotStore((s) => s.feesIncluded);
  // [2026-12-16] "실시간": the holdings at the current prices (off: KIS's balance - before the open its price is the previous close)
  const liveBal = win.opts.liveBal === true;
  const lb = useLiveBalance(tab === 'hold' && !win.min ? bal : null, liveBal, `${st?.mode || ''}|${st?.env || ''}|${st?.account || ''}|${acctEpoch}`);
  const holds = lb.holdings;
  const holdCols: Record<HCol, ColDef> = {
    name: { label: '종목' },
    qty: { label: '보유', num: true },
    sellable: { label: '매도가능', num: true },
    avg: { label: `평균단가${net ? ' (순)' : ''}`, num: true },
    price: { label: '현재가', num: true },
    value: { label: '평가금액', num: true },
    pnl: { label: `평가손익${net ? ' (순)' : ''}`, num: true },
    pct: { label: '수익률', num: true },
    act: { label: '주문', name: '매도 버튼' },
  };
  const fShown = useCols<FCol>(win, 'fcols', FILL_ORDER).shown;
  const hShown = useCols<HCol>(win, 'hcols', HOLD_ORDER).shown;
  const oShown = useCols<OpCol>(win, 'ocols', OPEN_ORDER).shown;
  const setNet = useBotStore((s) => s.setFeesIncluded);
  // [2026-12-15] "제세금 포함": the average with the buy commission and the sell commission + tax in (selling at it nets 0)
  const avgOf = useCallback((h: { avgPrice: number }) => (net ? Math.round(breakEvenPrice(h.avgPrice)) : h.avgPrice), [net]);
  const avgTitle = useCallback(
    (h: { avgPrice: number }) => (net ? `제세금 포함 평균단가 - 이 가격에 팔면 ${feeLabel()} 뒤 손익 0 (증권사 평균단가 ${fmtInt(h.avgPrice)}원)` : undefined),
    [net],
  );
  const pnlOf = useCallback((h: { pnl: number; avgPrice: number; price: number; qty: number }) => (net ? h.pnl - tradeCosts(h.avgPrice, h.price, h.qty) : h.pnl), [net]);
  const pctOf = useCallback(
    (h: { pnl: number; pnlPct: number; avgPrice: number; price: number; qty: number }) => (net && h.avgPrice > 0 && h.qty > 0 ? (pnlOf(h) / (h.avgPrice * h.qty)) * 100 : h.pnlPct),
    [net, pnlOf],
  );
  const pnlSum = useMemo(() => holds.reduce((s, h) => s + pnlOf(h), 0), [holds, pnlOf]);
  const fillSum = useMemo(() => (fills || []).reduce((s, f) => ({ ...s, [f.side]: s[f.side] + f.amount }), { buy: 0, sell: 0 }), [fills]);
  const costSum = useMemo(() => holds.reduce((s, h) => s + h.avgPrice * h.qty, 0), [holds]);
  const maxQty = edit ? edit.remain : side === 'buy' ? buyable?.qty ?? 0 : holding?.sellable ?? 0;
  const unit = !orderNeedsPrice(type) ? live?.price || 0 : priceNum;
  const amount = unit * qtyNum;

  const problem = edit
    ? reviseProblem({ no: edit.no, branch: edit.branch, kind: 'revise', type: 'limit', price: priceNum, qty: edit.remain })
    : orderProblem({ code, side, type, qty: qtyNum, price: priceNum }, { upper: live?.upper, lower: live?.lower });
  const over = !edit && qtyNum > 0 && ready && (side === 'buy' ? buyable !== null : bal !== null) && qtyNum > maxQty;

  /** the order being revised belongs to another symbol than the one shown: the shown book / quote are not its prices */
  const otherEdit = !!edit && edit.code !== code;
  const stepBase = otherEdit ? 0 : live?.price || 0;
  const setSide = (s: OrderSide) => {
    setOpts(win.id, { side: s });
    setEdit(null);
    setMsg(null);
  };
  const after = async (ok: boolean, text: string) => {
    setMsg({ ok, text });
    setBuyableRes(null); // the amount from before the order is not used any more
    await loadAccount();
    if (side === 'buy') await loadBuyableNow.current();
  };
  const submit = async () => {
    if (busy || !ready || problem) return;
    setBusy(true);
    setMsg(null);
    try {
      if (edit) {
        const r = await window.hts.orderRevise({ no: edit.no, branch: edit.branch, kind: 'revise', type: 'limit', price: priceNum, qty: edit.remain, venue: edit.venue, code: edit.code, side: edit.side });
        await after(r.ok, r.ok ? `정정 접수 - 주문번호 ${r.data.no}` : r.error);
        if (r.ok) setEdit(null);
      } else {
        const r = await window.hts.orderPlace({ code, side, type, qty: qtyNum, price: !orderNeedsPrice(type) ? 0 : priceNum });
        await after(r.ok, r.ok ? `${side === 'buy' ? '매수' : '매도'} 주문 접수 - 주문번호 ${r.data.no}` : r.error);
        if (r.ok) setQty('');
      }
    } finally {
      setBusy(false);
    }
  };
  const cancel = async (o: OpenOrder) => {
    if (busy) return;
    setBusy(true);
    setMsg(null);
    manualCancelRef.current.add(o.no);
    try {
      const r = await window.hts.orderRevise({ no: o.no, branch: o.branch, kind: 'cancel', type: o.type, price: 0, qty: o.remain, venue: o.venue, code: o.code, side: o.side });
      if (!r.ok) manualCancelRef.current.delete(o.no);
      await after(r.ok, r.ok ? `취소 접수 - 주문번호 ${r.data.no}` : r.error);
      if (edit?.no === o.no) setEdit(null);
    } finally {
      setBusy(false);
    }
  };
  const cancelAll = async () => {
    if (busy || !open.length) return;
    setBusy(true);
    setMsg(null);
    const tracked = open.map((o) => o.no);
    for (const no of tracked) manualCancelRef.current.add(no);
    try {
      const r = await window.hts.orderCancelAll();
      if (!r.ok) {
        for (const no of tracked) manualCancelRef.current.delete(no);
        await after(false, r.error);
        return;
      }
      const d = r.data;
      const summary = d.failed.length
        ? `전체 ${d.total}건 중 ${d.cancelled}건 취소 · 실패 ${d.failed.length}건 · 잔여 미체결 ${d.remaining}건 (${d.failed[0]})`
        : `미체결 ${d.cancelled}건 취소 요청 완료 (잔여 미체결 ${d.remaining}건)`;
      await after(d.failed.length === 0, summary);
      setEdit(null);
    } finally {
      setBusy(false);
    }
  };
  /** [2026-12-01] (user 2026-12-01) an open order's row: the window (and the linked windows) go to its symbol and its side */
  const goOrder = (o: { code: string; side: OrderSide }) => {
    if (o.side !== side) setOpts(win.id, { side: o.side });
    if (o.code !== code) setCodeAll(o.code);
  };
  const startEdit = (o: OpenOrder) => {
    if (o.code !== code) {
      // the form of the order's symbol first; the code effect starts the revise
      pendingEdit.current = o;
      goOrder(o);
      return;
    }
    setEdit(o);
    setType('limit');
    priced.current = code; // the first quote of the symbol no longer fills the price
    setPrice(String(o.price));
    setMsg(null);
  };
  const saveAccount = async (text: string | null) => {
    const r = await window.hts.orderSetAccount(text);
    if (r.ok) {
      announceAccountChange(); // [2026-12-16] the 잔고 window drops the previous account's balance
      prevOpenRef.current = null; // [2026-12-16] (Codex review) no fill notices from comparing two accounts' open orders
      manualCancelRef.current.clear();
      setSt(r.data);
      // another account: what was read for the previous one goes (the next poll reads the new one)
      acctGen.current++;
      setBal(null);
      setOpen([]);
      setFills(null);
      setEdit(null);
      setQty('');
      setAcctText('');
      setAcctOpen(false);
      setMsg(null);
    } else setMsg({ ok: false, text: r.error });
  };

  const s = live ? signOf(live.sign, live.change) : 0;
  const sideKo = side === 'buy' ? '매수' : '매도';
  const needAccount = st?.mode === 'kis' && !st.account;
  return (
    <div className={`ord-win ord-${side}`}>
      <div className="q-head">
        <div className="q-id">
          <SymbolSearch compact value={code} onPick={(c) => setCode(win.id, c)} />
          <b className="q-name">{sym?.name || code}</b> <span className="mono muted">{code}</span> {sym?.nxt && <NxtMark />}
          {st?.mode === 'demo' ? <b className="flag">데모</b> : st?.mode === 'kis' ? <b className={`flag${st.env === 'real' ? ' warn' : ''}`}>{st.env === 'real' ? '실전' : '모의'}</b> : null}
        </div>
        {live && (
          <div className={`q-price ${upDown(s)}`}>
            {fmtInt(live.price)}
            <span className="q-chg">
              {arrow(live.sign, live.change)} {fmtInt(Math.abs(live.change))} {fmtPct(live.changePct)}
            </span>
          </div>
        )}
      </div>
      <div className="ord-main">
        <div className="ord-book">
          {book ? (
            <OrderBookView ob={book} win={win} price={live?.price} prevClose={live?.prevClose} onPick={(p) => !otherEdit && ((priced.current = code), setPrice(String(p)), setType('limit'))} />
          ) : (
            <div className="empty small">{ob.error || '호가 불러오는 중…'}</div>
          )}
        </div>
        <div className="ord-form">
          <div className="ord-side">
            <button className={side === 'buy' ? 'on buy' : 'buy'} onClick={() => setSide('buy')}>
              매수
            </button>
            <button className={side === 'sell' ? 'on sell' : 'sell'} onClick={() => setSide('sell')}>
              매도
            </button>
          </div>
          <div className="ord-acct">
            <span className="muted">계좌</span>
            <b>{st?.account || '-'}</b>
            {st?.mode === 'kis' && st.account && (
              <button className="mini" onClick={() => setAcctOpen(!acctOpen)}>
                변경
              </button>
            )}
          </div>
          {(needAccount || acctOpen) && (
            <div className="ord-acct-form">
              <input
                value={acctText}
                placeholder="계좌번호 10자리 (예: 12345678-01)"
                inputMode="numeric"
                onChange={(e) => setAcctText(e.target.value)}
                onKeyDown={(e) => e.key === 'Enter' && void saveAccount(acctText)}
              />
              <button className="primary" onClick={() => void saveAccount(acctText)}>
                저장
              </button>
              {st?.account && (
                <button onClick={() => window.confirm('저장된 계좌번호를 지울까요? 지우면 주문할 수 없습니다.') && void saveAccount(null)} title="저장된 계좌번호 삭제">
                  삭제
                </button>
              )}
              <p className="muted small">이 PC 에 암호화해 저장합니다 ({st?.env === 'paper' ? '모의' : '실전'} 서버용). 로그인한 앱키의 계좌여야 합니다.</p>
            </div>
          )}
          {!ready && !needAccount && <p className="ord-note">{st?.reason || '주문 상태 확인 중…'}</p>}
          {edit && (
            <p className="ord-note edit">
              정정: {edit.name} {edit.side === 'buy' ? '매수' : '매도'} {fmtInt(edit.price)}원 · 잔량 {fmtInt(edit.remain)}주 (주문 {edit.no}){' '}
              <button className="mini" onClick={() => setEdit(null)}>
                정정 그만
              </button>
            </p>
          )}
          <div className="ord-rows">
            <span>유형</span>
            <span style={{ display: 'flex', gap: 4, alignItems: 'center' }}>
              <span className="seg" style={{ flex: 1 }}>
                <button className={type === 'limit' ? 'on' : ''} onClick={() => setType('limit')}>
                  지정가
                </button>
                <button className={type === 'market' ? 'on' : ''} disabled={!!edit} onClick={() => setType('market')}>
                  시장가
                </button>
              </span>
              <select
                aria-label="KRX 추가 주문 유형"
                disabled={!!edit}
                value={type === 'limit' || type === 'market' ? '' : type}
                onChange={(e) => e.target.value && setType(e.target.value as OrderType)}
                title="KRX 추가 주문 유형 (조건부지정가 · 최유리지정가 · IOC · FOK)"
                style={{ width: 'auto', minWidth: 96 }}
              >
                <option value="">추가유형 ▾</option>
                <option value="cond_limit">조건부지정가</option>
                <option value="best_limit">최유리지정가</option>
                <option value="ioc_limit">IOC지정가</option>
                <option value="fok_limit">FOK지정가</option>
              </select>
            </span>
            <span>가격</span>
            <span className="ord-step">
              <button disabled={!orderNeedsPrice(type) || !(priceNum || stepBase)} onClick={() => ((priced.current = code), setPrice(String(stepPrice(priceNum || stepBase, -1))))} title="한 호가 아래">
                −
              </button>
              <input
                className="num"
                inputMode="numeric"
                disabled={!orderNeedsPrice(type)}
                value={!orderNeedsPrice(type) ? '' : price === '' ? '' : Number(price).toLocaleString('ko-KR')}
                placeholder={!orderNeedsPrice(type) ? ORDER_TYPE_KO[type] : '가격'}
                onChange={(e) => ((priced.current = code), setPrice(digits(e.target.value)))}
                onKeyDown={(e) => e.key === 'Enter' && void submit()}
              />
              <button disabled={!orderNeedsPrice(type) || !(priceNum || stepBase)} onClick={() => ((priced.current = code), setPrice(String(stepPrice(priceNum || stepBase, 1))))} title="한 호가 위">
                +
              </button>
              <u>원</u>
            </span>
            <span>수량</span>
            <span className="ord-step">
              <button disabled={!!edit} onClick={() => setQty(String(Math.max(0, qtyNum - 1) || ''))}>
                −
              </button>
              <input
                className="num"
                inputMode="numeric"
                disabled={!!edit}
                value={edit ? edit.remain.toLocaleString('ko-KR') : qty === '' ? '' : Number(qty).toLocaleString('ko-KR')}
                placeholder="수량"
                onChange={(e) => setQty(digits(e.target.value))}
                onKeyDown={(e) => e.key === 'Enter' && void submit()}
              />
              <button disabled={!!edit} onClick={() => setQty(String(qtyNum + 1))}>
                +
              </button>
              <u>주</u>
            </span>
            <span />
            <span className="ord-pct">
              {PCTS.map((p) => (
                <button key={p} className="mini" disabled={!!edit || !(maxQty > 0)} onClick={() => setQty(String(Math.floor((maxQty * p) / 100) || ''))} title={`${side === 'buy' ? '매수' : '매도'}가능수량의 ${p}%`}>
                  {p}%
                </button>
              ))}
            </span>
            <span>주문금액</span>
            <b className="num">
              {amount > 0 ? `${fmtInt(amount)}원` : '-'}
              {type === 'market' && amount > 0 && <small className="muted"> (현재가 기준)</small>}
            </b>
          </div>
          <div className="kv-grid ord-info">
            <span>예수금</span>
            <b>{bal ? `${fmtInt(bal.cash)}원` : '-'}</b>
            <span title="D+2 예수금 (가수도 정산 금액)">D+2 예수금</span>
            <b>{bal ? `${fmtInt(bal.cashD2)}원` : '-'}</b>
            {side === 'buy' ? (
              <>
                <span title="미수 없이 살 수 있는 금액">주문가능금액</span>
                <b>{buyable ? `${fmtInt(buyable.amount)}원` : '-'}</b>
                <span title={`미수 없이 살 수 있는 수량 (${type === 'market' ? '시장가' : '입력한 가격'} 기준)`}>매수가능수량</span>
                <b>{buyable ? `${fmtInt(buyable.qty)}주` : '-'}</b>
              </>
            ) : (
              <>
                <span>보유수량</span>
                <b>{bal ? `${fmtInt(holding?.qty ?? 0)}주` : '-'}</b>
                <span>매도가능수량</span>
                <b>{bal ? `${fmtInt(holding?.sellable ?? 0)}주` : '-'}</b>
                <span>평균단가{net ? ' (순)' : ''}</span>
                <b title={holding ? avgTitle(holding) : undefined}>{holding ? `${fmtInt(avgOf(holding))}원` : '-'}</b>
                <span>평가손익{net ? ' (순)' : ''}</span>
                <b className={holding ? upDown(Math.sign(pnlOf(holding))) : ''}>{holding ? `${fmtInt(pnlOf(holding))}원 (${fmtPct(pctOf(holding))})` : '-'}</b>
              </>
            )}
          </div>
          {/* [2026-12-01] the exchange a new order goes to now (the main process decides again when the order is sent) */}
          {!edit && venue && venue.code === code && (
            <p className={`ord-venue${venue.venue === 'NXT' ? ' nxt' : ''}`} title="NXT 거래 가능 종목은 NXT 프리마켓(08:00~08:50) · 애프터마켓(15:40~20:00)에 NXT로, 그 밖에는 KRX로 주문합니다">
              주문 시장 <b>{venue.label}</b>
              {venue.venue === 'NXT' && type !== 'limit' ? <span className="bad"> · NXT 는 지정가만</span> : null}
            </p>
          )}
          {botConflict && (
            <p className={`ord-warn ${botConflict.tone}`} title="AutoBot 보유 현황(r016 holdings) 기준 충돌 안내 — 실제 주문은 아래 주문 버튼을 눌러야 실행됩니다">
              {botConflict.text}
            </p>
          )}
          <p className={`ord-msg${msg ? (msg.ok ? ' ok' : ' bad') : over ? ' bad' : ''}`}>
            {msg ? msg.text : over ? `${sideKo}가능수량(${fmtInt(maxQty)}주)을 넘는 수량입니다.` : (qtyNum > 0 || edit) && problem ? problem : loadErr || `호가 단위 ${fmtInt(tickSize(priceNum || live?.price || 0))}원`}
          </p>
          <button className={`ord-go ${edit ? 'edit' : side}`} disabled={busy || !ready || !!problem} onClick={() => void submit()}>
            {busy ? '전송 중…' : edit ? '정정 주문' : `현금 ${sideKo}`}
          </button>
        </div>
      </div>
      <div className="q-tabs">
        {/* [2026-11-26] 잔고 tab beside the open orders (user 2026-11-26) */}
        <span className="seg">
          <button className={tab === 'open' ? 'on' : ''} onClick={() => setTab('open')}>
            미체결 {open.length}
          </button>
          <button className={tab === 'fills' ? 'on' : ''} onClick={() => setTab('fills')} title="오늘 체결된 주문 (같은 계좌의 봇 주문 포함)">
            체결{fills ? ` ${fills.length}` : ''}
          </button>
          <button className={tab === 'hold' ? 'on' : ''} onClick={() => setTab('hold')}>
            잔고 {bal ? bal.holdings.length : 0}
          </button>
        </span>
        {tab === 'fills' && fills && (
          <span className="ord-sum">
            <span className="muted">매수</span> <b className="up">{fmtInt(fillSum.buy)}원</b> <span className="muted">매도</span> <b className="down">{fmtInt(fillSum.sell)}원</b>
          </span>
        )}
        {tab === 'hold' && bal && (
          <span className="ord-sum">
            <span className="muted">총평가</span> <b title={liveBal ? `증권사 잔고 총평가 ${fmtInt(bal.total)}원` : undefined}>{fmtInt(lb.total)}원</b> <span className="muted">평가손익{net ? ' (제세금 포함)' : ''}</span>{' '}
            <b className={upDown(Math.sign(pnlSum))}>
              {fmtInt(pnlSum)}원{costSum > 0 ? ` (${fmtPct((pnlSum / costSum) * 100)})` : ''}
            </b>
            <label className="check" title={`평가손익에서 지금 팔 때의 예상 거래 비용을 뺍니다: ${feeLabel()} (보유 현황 / 매매 결과와 같은 설정)`}>
              <input type="checkbox" checked={net} onChange={(e) => setNet(e.target.checked)} /> 제세금 포함
            </label>
            <label
              className="check"
              title={`켜면 현재가 · 평가금액 · 평가손익 · 수익률 · 총평가를 보유 종목의 지금 시세로 계산합니다 (3초마다, NXT 단독 시간에는 NXT 가격). 끄면 증권사 잔고 그대로 - 장 시작 전에는 전일 종가 기준${lb.error ? ` · 시세 오류: ${lb.error}` : ''}`}
            >
              <input type="checkbox" checked={liveBal} onChange={(e) => setOpts(win.id, { liveBal: e.target.checked })} /> 실시간{liveBal && lb.error ? ' ⚠' : ''}
            </label>
          </span>
        )}
        <span>
          {loadErr && <span className="down small">{loadErr} </span>}
          {tab === 'open' && (
            <button
              className="mini danger-text"
              disabled={!ready || busy || !open.length}
              title="현재 계좌의 모든 미체결 주문을 확인 후 일괄 취소합니다"
              onClick={() => void cancelAll()}
            >
              미체결 전체 취소
            </button>
          )}
          {tab === 'fills' && window.api?.saveText && (
            <button
              className="mini"
              disabled={!fills?.length}
              title="오늘 체결 내역을 CSV 파일로 저장합니다"
              onClick={() => {
                if (!fills?.length) return;
                const ymd = new Date(Date.now() + 9 * 3600000).toISOString().slice(0, 10).replace(/-/g, '');
                void window.api.saveText(`계좌체결_${ymd}.csv`, fillsRowsCsv(fills)).then((r) => {
                  if (r.ok) setMsg({ ok: true, text: `CSV 저장 완료: ${r.path}` });
                  else if (!r.canceled) setMsg({ ok: false, text: `CSV 저장 실패: ${r.error || '오류'}` });
                });
              }}
            >
              CSV 저장
            </button>
          )}
          <button className="mini" disabled={!ready} onClick={() => void loadAccount()}>
            새로고침
          </button>
        </span>
      </div>
      <div className="q-tab-body">
        {tab === 'fills' && (
          <table className="grid q-cols">
            <MovableHead win={win} cols={FILL_COLS} all={FILL_ORDER} oKey="fcols" wKey="fw" fit="time" />
            <tbody>
              {(fills || []).map((f) => (
                <tr key={f.no + f.side} className={f.code === code ? 'sel' : ''} onClick={() => goOrder(f)} title="누르면 이 체결의 종목 · 매수/매도로 바꿉니다 (차트 · 현재가 등 다른 창도 함께)">
                  {fShown.map((k) => {
                    switch (k) {
                      case 'time':
                        return <td key={k} className="mono">{hms(f.time)}</td>;
                      case 'name':
                        return (
                          <td key={k}>
                            {f.name || f.code} <span className="mono muted">{f.code}</span>
                          </td>
                        );
                      case 'side':
                        return <td key={k} className={f.side === 'buy' ? 'up' : 'down'}>{f.side === 'buy' ? '매수' : '매도'}</td>;
                      case 'price':
                        return <td key={k} className="num">{fmtInt(f.price)}</td>;
                      case 'qty':
                        return <td key={k} className="num">{fmtInt(f.qty)}</td>;
                      case 'amount':
                        return <td key={k} className="num">{fmtInt(f.amount)}</td>;
                      case 'oprice':
                        return <td key={k} className="num">{f.ordPrice > 0 ? fmtInt(f.ordPrice) : '시장가'}</td>;
                      default:
                        return <td key={k} className="num">{fmtInt(f.ordQty)}</td>;
                    }
                  })}
                </tr>
              ))}
              {!(fills || []).length && (
                <tr>
                  <td colSpan={fShown.length} className="center muted">
                    {ready ? (fills ? '오늘 체결된 주문이 없습니다' : '체결 내역 불러오는 중…') : st?.reason || ''}
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        )}
        {tab === 'hold' && (
          <table className="grid q-cols">
            <MovableHead win={win} cols={holdCols} all={HOLD_ORDER} oKey="hcols" wKey="hw" />
            <tbody>
              {holds.map((h, i) => (
                <tr
                  key={`${h.code}:${i}`}
                  className={h.code === code ? 'sel' : ''}
                  onClick={() => goOrder({ code: h.code, side: 'sell' })}
                  title="누르면 이 종목의 매도 주문으로 바꿉니다 (차트 · 현재가 등 다른 창도 함께, 가격까지 채우려면 [매도])"
                >
                  {hShown.map((k) => {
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
                          <td key={k} className="num" title={avgTitle(h)}>
                            {fmtInt(avgOf(h))}
                          </td>
                        );
                      case 'price':
                        // [2026-12-08] (user 2026-12-08) coloured by 전일 대비 like a quote (was: vs the average price)
                        return (
                          <td key={k} className={`num ${upDown(Math.sign(dayChange(h) ?? h.price - h.avgPrice))}`} title={dayChange(h) === undefined ? '평균단가 대비 (전일 종가를 읽지 못함)' : `전일 대비 ${dayChange(h)! > 0 ? '+' : ''}${fmtInt(dayChange(h)!)}${prevClose[h.code] ? ` (${fmtPct((h.price / prevClose[h.code] - 1) * 100)})` : ''}`}>
                            {fmtInt(h.price)}
                          </td>
                        );
                      case 'value':
                        return <td key={k} className="num">{fmtInt(h.price * h.qty)}</td>;
                      case 'pnl':
                        return <td key={k} className={`num ${upDown(Math.sign(pnlOf(h)))}`}>{fmtInt(pnlOf(h))}</td>;
                      case 'pct':
                        return <td key={k} className={`num ${upDown(Math.sign(pnlOf(h)))}`}>{fmtPct(pctOf(h))}</td>;
                      default:
                        return (
                          <td key={k} className="ord-act">
                            <button
                              className="mini"
                              disabled={!(h.sellable > 0)}
                              title="이 종목의 매도 주문을 현재가로 준비합니다 (전송은 주문 버튼과 확인 창을 거칩니다)"
                              onClick={(e) => (e.stopPropagation(), openOrder(h.code, 'sell', h.price))}
                            >
                              매도
                            </button>
                          </td>
                        );
                    }
                  })}
                </tr>
              ))}
              {!(bal?.holdings.length) && (
                <tr>
                  <td colSpan={hShown.length} className="center muted">
                    {ready ? (bal ? '보유 종목이 없습니다' : '잔고 불러오는 중…') : st?.reason || ''}
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        )}
        <table className="grid q-cols" hidden={tab !== 'open'}>
          <MovableHead win={win} cols={OPEN_COLS} all={OPEN_ORDER} oKey="ocols" wKey="ow" fit="time" />
          <tbody>
            {open.map((o) => (
              <tr
                key={o.no}
                className={edit?.no === o.no || (!edit && o.code === code) ? 'sel' : ''}
                onClick={() => goOrder(o)}
                title="누르면 이 주문의 종목 · 매수/매도로 바꿉니다 (차트 · 현재가 등 다른 창도 함께)"
              >
                {oShown.map((k) => {
                  switch (k) {
                    case 'time':
                      return <td key={k} className="mono">{hms(o.time)}</td>;
                    case 'name':
                      return <td key={k}>{o.name || o.code}</td>;
                    case 'side':
                      return <td key={k} className={o.side === 'buy' ? 'up' : 'down'}>{o.side === 'buy' ? '매수' : '매도'}</td>;
                    case 'price':
                      return <td key={k} className="num">{o.type === 'market' ? '시장가' : fmtInt(o.price)}</td>;
                    case 'qty':
                      return <td key={k} className="num">{fmtInt(o.qty)}</td>;
                    case 'remain':
                      return <td key={k} className="num">{fmtInt(o.remain)}</td>;
                    default:
                      return (
                        <td key={k} className="ord-act">
                          <button className="mini" disabled={busy || o.type === 'market'} onClick={(e) => (e.stopPropagation(), startEdit(o))} title="남은 수량의 가격을 바꿉니다 (그 종목으로 바꾼 뒤)">
                            정정
                          </button>
                          <button className="mini" disabled={busy} onClick={(e) => (e.stopPropagation(), void cancel(o))} title="남은 수량을 모두 취소합니다">
                            취소
                          </button>
                        </td>
                      );
                  }
                })}
              </tr>
            ))}
            {!open.length && (
              <tr>
                <td colSpan={oShown.length} className="center muted">
                  {ready ? '미체결 주문이 없습니다' : st?.reason || ''}
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
