/*
 * Update log
 * - [2026-12-29] type=feat owner=claude - (user 2026-12-29) 통합 내역: the account's filled orders of a day (bot + MTS / order window) in
 *   one list by ORDER time, each with whose order it was (r003's order numbers, Snapshot.orderBook), a state per symbol and the realized
 *   P&L split by whose sale it was. Display only: nothing here decides or sends an order.
 *
 * Whose order: r003 logs the number of every order it sends, and names the direct ones it finds ("직접 매수 / 매도 N주 (order ...)").
 * An account order the log does not name is a direct one, unless it is younger than UNSURE_MS (the bot may not have written its line
 * yet) or the day's bot log could not be read at all.
 *
 * A direct sale the records do not settle (sold together with the user's own shares in one order, or a bot share that went without a
 * record) is 'unsure': listed, but in none of the three sums.
 *
 * Cost of a sale: a bot sale / a direct sale of the bot's shares = the cost the bot recorded; the others = moving average of the day's
 * fills. Shares carried in from earlier days have no known cost here: such a sale shows no P&L.
 */

import { kstToEpoch, ymdDash } from './time';
import { pnlKrw, pnlPct } from './fees';
import type { OrderBook, Trade } from './types';
import { toCsv } from './csvExport';

/** one filled order of the account (AutoBotHtsH shared/order Fill) */
export interface AccountFill {
  no: string;
  code: string;
  name: string;
  side: 'buy' | 'sell';
  /** order time HHMMSS */
  time: string;
  qty: number;
  price: number;
  amount: number;
}

/** wait = too new to say, unknown = the bot's log of the day is not there */
export type OrderBy = 'bot' | 'hand' | 'wait' | 'unknown';
/** whose sale: the bot's / a direct sale of shares the bot held / a symbol handed over to the user / the user's own shares / not settled */
export type SaleKind = 'bot' | 'hand' | 'handed' | 'own' | 'unsure';
export const SALE_KINDS: SaleKind[] = ['bot', 'hand', 'handed', 'own', 'unsure'];
export const SALE_KIND_KO: Record<SaleKind, string> = {
  bot: '봇 청산',
  hand: '직접 매도 (봇 매수분)',
  handed: '직접 관리로 넘어간 종목',
  own: '직접 매매',
  unsure: '분류 미확정',
};

export interface UnifiedRow extends AccountFill {
  ts: number;
  by: OrderBy;
  strategy?: 'rule' | 'edge' | 'vwap';
  reason: string;
  /** sells only */
  sale?: SaleKind;
  cost?: number;
  pnlKrw?: number;
  pnlPct?: number;
  /** the cost is an estimate (see approxWhy) */
  approx?: boolean;
}

export type SymbolState = '보유 중' | '봇 청산' | '직접 매도' | '봇 청산 + 직접 매도' | '직접 관리' | '직접 관리 · 매도 끝' | '직접 매매' | '확인 중';

export interface UnifiedSymbol {
  code: string;
  name: string;
  state: SymbolState;
  botBuy: number;
  botSell: number;
  handBuy: number;
  handSell: number;
  /** shares of orders whose sender is not known (by wait / unknown) */
  unsureQty: number;
  /** shares the account holds now; undefined = not known (a past day / the balance could not be read) */
  held?: number;
  /** the bot's shares now */
  botShare: number;
  pnl: number;
  /** sells whose P&L is not known */
  unknown: number;
  sells: number;
  lastTs: number;
}

export interface SaleSum {
  n: number;
  wins: number;
  pnl: number;
  unknown: number;
}
export interface Unified {
  rows: UnifiedRow[];
  symbols: UnifiedSymbol[];
  sums: Record<SaleKind, SaleSum>;
}

const UNSURE_MS = 3 * 60_000;

export interface UnifiedInput {
  /** YYYYMMDD */
  date: string;
  fills: AccountFill[];
  book: OrderBook | undefined;
  /** the bot's real trades of the day (gross) */
  trades: Trade[];
  /** shares held now per symbol; null = not known */
  held: Map<string, number> | null;
  /** P&L after the estimated costs */
  net: boolean;
  /** the moment the log and the fills are seen at (a time replay: its cursor - later orders are left out) */
  now: number;
}

const normNo = (no: string) => String(no).replace(/^0+/, '');

export function buildUnified(a: UnifiedInput): Unified {
  const book: OrderBook = a.book || { read: false, orders: {}, share: {}, handed: {} };
  const rows: UnifiedRow[] = a.fills
    .filter((f) => f.qty > 0 && /^\d{6}$/.test(f.time))
    .map((f) => {
      const ts = kstToEpoch(ymdDash(a.date), `${f.time.slice(0, 2)}:${f.time.slice(2, 4)}:${f.time.slice(4, 6)}`);
      const o = book.orders[normNo(f.no)];
      const src = o && o.code === f.code && o.side === f.side ? o : undefined;
      const by: OrderBy = src ? src.by : !book.read ? 'unknown' : a.now - ts < UNSURE_MS ? 'wait' : 'hand';
      return { ...f, no: normNo(f.no), ts, by, strategy: src?.strategy, reason: src?.reason || '' };
    })
    .filter((r) => r.ts <= a.now)
    .sort((x, y) => x.ts - y.ts || Number(x.no) - Number(y.no));

  // the bot's records of its sells and of the direct sales of its shares
  const handRec = new Map<string, Trade[]>();
  const handRecs: { t: Trade; nos: string[] }[] = [];
  const botSells: Trade[] = [];
  for (const t of a.trades) {
    if (t.side !== 'SELL' || t.paper) continue;
    if (t.hand) {
      const nos: string[] = [];
      const list = /\border=([\d:,]+)/.exec(t.raw)?.[1] || '';
      for (const k of list.split(',')) {
        const [d, no] = k.split(':');
        if (d !== a.date || !no) continue;
        nos.push(normNo(no));
        handRec.set(normNo(no), [...(handRec.get(normNo(no)) || []), t]);
      }
      handRecs.push({ t, nos });
    } else botSells.push(t);
  }
  // orders of records that sold more than the bot had: the rest was the user's own, which order took which is not known. Records that
  // share an order (one filled in two readings) are weighed together
  const mixed = new Set<string>();
  const seen = new Set<Trade>();
  const sellQty = new Map(rows.filter((r) => r.side === 'sell').map((r) => [r.no, r.qty]));
  for (const first of handRecs) {
    if (seen.has(first.t)) continue;
    seen.add(first.t);
    const nos = new Set(first.nos);
    let recorded = first.t.qty;
    for (let grown = true; grown; ) {
      grown = false;
      for (const x of handRecs) {
        if (seen.has(x.t) || !x.nos.some((n) => nos.has(n))) continue;
        seen.add(x.t);
        x.nos.forEach((n) => nos.add(n));
        recorded += x.t.qty;
        grown = true;
      }
    }
    if ([...nos].reduce((n, no) => n + (sellQty.get(no) || 0), 0) > recorded) nos.forEach((n) => mixed.add(n));
  }
  const usedSell = new Set<Trade>();
  const botSellOf = (r: UnifiedRow): Trade | undefined => {
    // the block has no order number: only one of the same quantity at the same price (0.5 % for an average of several fills), and
    // the same reason (a repriced order has none). Any other sale takes the average cost of the day
    let best: Trade | undefined;
    for (const t of botSells) {
      if (t.code !== r.code || usedSell.has(t) || t.qty !== r.qty || !(Math.abs(t.price - r.price) <= r.price * 0.005)) continue;
      if (!r.reason || r.reason !== t.reason || t.ts < r.ts - UNSURE_MS) continue;
      if (!best || Math.abs(t.ts - r.ts) < Math.abs(best.ts - r.ts)) best = t;
    }
    if (best) usedSell.add(best);
    return best;
  };

  const byCode = new Map<string, UnifiedRow[]>();
  for (const r of rows) byCode.set(r.code, [...(byCode.get(r.code) || []), r]);
  const symbols: UnifiedSymbol[] = [];
  const sums = Object.fromEntries(SALE_KINDS.map((k) => [k, { n: 0, wins: 0, pnl: 0, unknown: 0 }])) as Record<SaleKind, SaleSum>;

  for (const [code, list] of byCode) {
    const sum = (f: (r: UnifiedRow) => boolean) => list.reduce((n, r) => n + (f(r) ? r.qty : 0), 0);
    const bought = sum((r) => r.side === 'buy');
    const sold = sum((r) => r.side === 'sell');
    const held = a.held ? a.held.get(code) || 0 : undefined;
    // shares from earlier days: what is held now, taken back by the day's fills. Not known (or impossible: the balance and the fills
    // were read at different moments) -> assumed none, the results are marked as estimates
    const carried = held === undefined ? undefined : held - bought + sold;
    const sure = carried !== undefined && carried >= 0;
    let qty = sure ? (carried as number) : 0;
    let avg: number | undefined = qty > 0 ? undefined : 0;
    // the symbol is the user's from the direct buy that handed it over
    const ho = book.handed[code];
    const hoFrom = ho ? Math.min(ho.ts, list.find((r) => r.no === ho.no)?.ts ?? ho.ts) : Infinity;
    const botTraded = list.some((r) => r.by === 'bot') || ho !== undefined;
    const base = book.share[code];
    let share = base?.qty || 0;
    /** the bot's shares while the day is walked through (share = after its last line) */
    let run = 0;
    for (const r of list) {
      const src = book.orders[r.no];
      // the bot's fills its last share line does not include: the rest of a partly recorded order, or an order without a line of its
      // own (the bot saw the fill itself) sent after that line
      if (r.by === 'bot') {
        const open = src?.applied ? Math.max(0, r.qty - src.applied) : !base || r.ts > base.ts ? r.qty : 0;
        share = Math.max(0, share + (r.side === 'buy' ? open : -open));
      }
      if (r.by === 'bot') run = Math.max(0, run + (r.side === 'buy' ? r.qty : -r.qty));
      if (r.side === 'buy') {
        avg = qty > 0 ? (avg === undefined ? undefined : (avg * qty + r.price * r.qty) / (qty + r.qty)) : r.price;
        qty += r.qty;
        continue;
      }
      const recs = handRec.get(r.no);
      const rec = r.by === 'bot' ? botSellOf(r) : mixed.has(r.no) ? undefined : recs?.[0];
      // not in the bot's log yet: a sale before its last line would be there, so that line does not include it only when it is later
      const fresh = r.by === 'hand' && !src && (!base || r.ts > base.ts) && share > 0;
      if (r.by === 'bot') r.sale = 'bot';
      else if (r.by !== 'hand') r.sale = 'unsure';
      else if (r.ts >= hoFrom) r.sale = 'handed';
      else if (recs) r.sale = mixed.has(r.no) ? 'unsure' : 'hand';
      else if (fresh) r.sale = r.qty <= share && !sum((x) => x.by === 'hand' && x.side === 'buy') && !(carried && carried > run) ? 'hand' : 'unsure';
      // the bot held shares and either they went down with this sale without a recorded result (a rule holding), or the log has no line
      // of the sale at all
      else r.sale = run > 0 && (src?.share === undefined || src.share < run) ? 'unsure' : 'own';
      if (r.by === 'hand') run = src?.share !== undefined ? Math.min(run, src.share) : r.sale === 'hand' ? Math.max(0, run - r.qty) : run;
      if (rec && r.by === 'bot') {
        r.strategy = r.strategy || rec.strategy;
        r.reason = r.reason || rec.reason;
      }
      if (fresh) share = Math.max(0, share - r.qty);
      const known = rec && Number.isFinite(rec.buyPrice as number) && (rec.buyPrice as number) > 0;
      if (known) r.cost = rec.buyPrice;
      else if (avg !== undefined && avg > 0 && r.qty <= qty) {
        r.cost = avg;
        r.approx = !sure;
      }
      qty -= r.qty;
      if (qty <= 0) {
        qty = 0;
        avg = 0;
      }
      const s = sums[r.sale];
      s.n++;
      if (r.cost === undefined) {
        s.unknown++;
        continue;
      }
      r.pnlKrw = pnlKrw(r.cost, r.price, r.qty, a.net);
      r.pnlPct = pnlPct(r.cost, r.price, r.qty, a.net);
      s.pnl += r.pnlKrw;
      if (r.pnlKrw > 0) s.wins++;
    }
    share = Math.max(0, share);
    const left = held !== undefined ? held : qty;
    const sells = list.filter((r) => r.side === 'sell');
    const botOut = sells.some((r) => r.sale === 'bot');
    const handOut = sells.some((r) => r.sale === 'hand' || (r.sale === 'unsure' && r.by === 'hand' && botTraded));
    const state: SymbolState = ho
      ? left > 0 ? '직접 관리' : '직접 관리 · 매도 끝'
      : share > 0 ? '보유 중'
        : botOut && handOut ? '봇 청산 + 직접 매도'
          : botOut ? '봇 청산'
            : handOut ? '직접 매도'
              : botTraded || list.some((r) => r.by === 'wait' || r.by === 'unknown') ? '확인 중' : '직접 매매';
    symbols.push({
      code,
      name: list.find((r) => r.name)?.name || '',
      state,
      botBuy: sum((r) => r.by === 'bot' && r.side === 'buy'),
      botSell: sum((r) => r.by === 'bot' && r.side === 'sell'),
      handBuy: sum((r) => r.by === 'hand' && r.side === 'buy'),
      handSell: sum((r) => r.by === 'hand' && r.side === 'sell'),
      unsureQty: sum((r) => r.by === 'wait' || r.by === 'unknown'),
      held,
      botShare: ho ? 0 : share,
      pnl: sells.reduce((n, r) => n + (r.pnlKrw || 0), 0),
      unknown: sells.filter((r) => r.pnlKrw === undefined).length,
      sells: sells.length,
      lastTs: list[list.length - 1].ts,
    });
  }
  symbols.sort((x, y) => x.lastTs - y.lastTs);
  return { rows, symbols, sums };
}

export const ORDER_BY_KO: Record<OrderBy, string> = { bot: '봇', hand: '직접', wait: '확인 중', unknown: '확인 불가' };

export function unifiedCsv(rows: UnifiedRow[], states: Map<string, string>, net: boolean): string {
  return toCsv(
    ['주문시각', '종목코드', '종목명', '주체', '구분', '체결단가', '체결량', '체결금액', '원가', net ? '손익(순)' : '손익', net ? '수익률%(순)' : '수익률%', '매도 분류', '종목 상태', '사유', '주문번호'],
    rows.map((r) => [
      `${r.time.slice(0, 2)}:${r.time.slice(2, 4)}:${r.time.slice(4, 6)}`,
      r.code,
      r.name,
      ORDER_BY_KO[r.by],
      r.side === 'buy' ? '매수' : '매도',
      r.price,
      r.qty,
      r.amount,
      r.cost !== undefined ? Math.round(r.cost) : '',
      r.pnlKrw !== undefined ? Math.round(r.pnlKrw) : '',
      r.pnlPct !== undefined ? Number(r.pnlPct.toFixed(2)) : '',
      r.sale ? SALE_KIND_KO[r.sale] : '',
      states.get(r.code) || '',
      r.reason,
      r.no,
    ]),
  );
}
