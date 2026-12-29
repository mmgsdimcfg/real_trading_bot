// Update log
// - [2026-12-16] type=feat (user 2026-12-16) Balance.detail: the other sums of 주식잔고조회 output2 (BALANCE_FIELDS - D+1, today's /
//   yesterday's buy and sell amounts, costs, 순자산, 전일 총자산, ...) for the 잔고 window; liveHoldings() / liveValueDelta(): the
//   holdings at newer prices (잔고 "실시간" switch)
// - [2026-12-01] type=fix (user 2026-12-01: a buy at 08:3x went to KRX) orderVenue(): an NXT-tradable symbol on the real server is
//   ordered on NXT in the NXT-only hours (pre-market 08:00 - 08:50, after-market 15:40 - 20:00), KRX otherwise; OrderReq.venue ->
//   EXCG_ID_DVSN_CD (was always KRX); venueProblem(): NXT pre / after-market take limit orders only; orderText names [NXT]
// - [2026-11-26] type=feat (Order window (user 2026-11-26: real orders from the app). Pure part (tests/order.test.ts): the trading
//   allowlist - exactly the six account TRs the order window needs, each with its own path and tr_id per server (taken from the
//   official examples_llm/domestic_stock/{order_cash,order_rvsecncl,inquire_psbl_order,inquire_balance,inquire_psbl_rvsecncl,
//   inquire_daily_ccld}); the market-data allowlist of kis.ts is untouched and still rejects every one of them -, account number
//   parsing / masking, KRX tick sizes, order validation, the request bodies and the normalizers of the answers)
// - [2026-11-26] type=feat (Today's fills (user 2026-11-26): Fill + toFills() from 주식일별주문체결조회 with CCLD_DVSN 01 - one row per
//   order that has a filled quantity (the TR sums an order's fills: quantity, average price, amount; the time is the order's).
//   dailyParams() is the one builder of that TR's query (01 체결 / 02 미체결; every exchange on the real server, KRX on the paper one))

import type { KisEnv } from './kis';

export type OrderSide = 'buy' | 'sell';
export type OrderType = 'limit' | 'market' | 'cond_limit' | 'best_limit' | 'ioc_limit' | 'fok_limit';
export const ORDER_TYPES: OrderType[] = ['limit', 'market', 'cond_limit', 'best_limit', 'ioc_limit', 'fok_limit'];
export const ORDER_TYPE_KO: Record<OrderType, string> = {
  limit: '지정가',
  market: '시장가',
  cond_limit: '조건부지정가',
  best_limit: '최유리지정가',
  ioc_limit: 'IOC지정가',
  fok_limit: 'FOK지정가',
};
export const orderNeedsPrice = (t: OrderType): boolean => t !== 'market' && t !== 'best_limit';

export interface Account {
  /** 종합계좌번호, 8 digits */
  cano: string;
  /** 계좌상품코드, 2 digits */
  prod: string;
}

export interface OrderReq {
  code: string;
  side: OrderSide;
  type: OrderType;
  qty: number;
  /** limit price; ignored for a market order */
  price: number;
  /** [2026-12-01] exchange (EXCG_ID_DVSN_CD): set by the main process with orderVenue(); missing = KRX */
  venue?: OrderVenue;
}

export type OrderVenue = 'KRX' | 'NXT';

/**
 * [2026-12-01] (user 2026-12-01: a buy before 08:50 went to KRX) the exchange a new order goes to, by the KST time "HHMM" and the
 * symbol: an NXT-tradable symbol on the real server goes to NXT in the NXT-only hours - pre-market 08:00 - 08:50 and after-market
 * 15:40 - 20:00 (KRX has no continuous trading then) -, everything else to KRX (regular session, the 08:50 - 09:00 / 15:20 - 15:30
 * auctions, KRX-only symbols, the paper server which has no NXT). `nxt` undefined = not known -> KRX.
 */
export function orderVenue(hm: string, nxt: boolean | undefined, env: KisEnv): { venue: OrderVenue; label: string } {
  if (env !== 'real' || !nxt) return { venue: 'KRX', label: 'KRX' };
  if (hm >= '0800' && hm < '0850') return { venue: 'NXT', label: 'NXT 프리마켓 (08:00 ~ 08:50)' };
  if (hm >= '1540' && hm < '2000') return { venue: 'NXT', label: 'NXT 애프터마켓 (15:40 ~ 20:00)' };
  return { venue: 'KRX', label: 'KRX' };
}

/** [2026-12-01] what the exchange of a new order cannot take: NXT pre / after-market are limit orders only */
export function venueProblem(o: Pick<OrderReq, 'type'>, venue: OrderVenue): string {
  return venue === 'NXT' && o.type !== 'limit' ? 'NXT 프리 / 애프터마켓은 지정가 주문만 받습니다.' : '';
}

/** an open (unfilled) order as the window lists it */
export interface OpenOrder {
  /** 주문번호 */
  no: string;
  /** 주문채번지점번호 (KRX_FWDG_ORD_ORGNO of a revise / cancel) */
  branch: string;
  code: string;
  name: string;
  side: OrderSide;
  type: OrderType;
  price: number;
  qty: number;
  filled: number;
  /** quantity that can still be revised / cancelled */
  remain: number;
  /** HHMMSS */
  time: string;
  venue: string;
}

export interface Holding {
  code: string;
  name: string;
  qty: number;
  /** quantity that can be sold now */
  sellable: number;
  avgPrice: number;
  price: number;
  /** [2026-12-08] 전일 대비 (KIS bfdy_cprs_icdc / fltt_rt) - the current price's colour; missing for the demo trader */
  change?: number;
  changePct?: number;
  pnl: number;
  pnlPct: number;
}

export interface Balance {
  /** 예수금 */
  cash: number;
  /** D+2 예수금 (가수도정산금액) */
  cashD2: number;
  /** 총평가금액 */
  total: number;
  holdings: Holding[];
  /** [2026-12-16] the other sums of 주식잔고조회 output2 that came back (잔고 window); missing for the demo trader */
  detail?: BalanceDetail;
}

/** [2026-12-16] (user 2026-12-16: a 잔고 window with the account's assets in detail) the output2 fields shown, with their labels */
export const BALANCE_FIELDS = [
  ['nxdy_excc_amt', 'D+1 예수금', '익일정산금액'],
  ['thdt_buy_amt', '금일 매수금액', ''],
  ['thdt_sll_amt', '금일 매도금액', ''],
  ['thdt_tlex_amt', '금일 제비용', '오늘 체결의 수수료 · 세금'],
  ['bfdy_buy_amt', '전일 매수금액', ''],
  ['bfdy_sll_amt', '전일 매도금액', ''],
  ['scts_evlu_amt', '유가 평가금액', '보유 주식의 평가금액 (증권사 기준)'],
  ['pchs_amt_smtl_amt', '매입금액 합계', ''],
  ['evlu_amt_smtl_amt', '평가금액 합계', ''],
  ['evlu_pfls_smtl_amt', '평가손익 합계', ''],
  ['nass_amt', '순자산', '총평가 - 대출 등'],
  ['bfdy_tot_asst_evlu_amt', '전일 총자산', '전일 장 마감 기준 총자산 평가금액'],
  ['asst_icdc_amt', '자산 증감액', '전일 총자산 대비 (증권사 기준)'],
  ['tot_loan_amt', '총 대출금액', ''],
  ['cma_evlu_amt', 'CMA 평가금액', ''],
] as const;
export type BalanceKey = (typeof BALANCE_FIELDS)[number][0];
export type BalanceDetail = Partial<Record<BalanceKey, number>>;

/** [2026-12-16] a newer price of a held symbol (multi-price poll or the realtime feed) */
export interface LivePrice {
  price: number;
  change?: number;
  changePct?: number;
}

/** [2026-12-16] (user 2026-12-16: the 잔고 list showed the previous close before the open) the holdings at the newer prices:
 *  평가손익 = KIS's + (new price - KIS's price) x qty (KIS's own base is kept), 수익률 over the bought amount; rows without a newer
 *  price stay as KIS sent them */
export function liveHoldings(hs: Holding[], px: Record<string, LivePrice | undefined>): Holding[] {
  return hs.map((h) => {
    const p = px[h.code];
    if (!p || !(p.price > 0)) return h;
    // the same price: only 전일 대비 may be newer (the demo trader / an old balance has none)
    if (p.price === h.price) return p.change === undefined && p.changePct === undefined ? h : { ...h, change: p.change ?? h.change, changePct: p.changePct ?? h.changePct };
    const pnl = h.pnl + (p.price - h.price) * h.qty;
    const cost = h.avgPrice * h.qty;
    return { ...h, price: p.price, change: p.change ?? h.change, changePct: p.changePct ?? h.changePct, pnl, pnlPct: cost > 0 ? (pnl / cost) * 100 : h.pnlPct };
  });
}

/** [2026-12-16] how much the holdings' value moved from KIS's balance to the live one (added to 총평가): the two sums' difference
 *  (Codex review: not keyed by code - two rows of one symbol overwrote each other) */
export function liveValueDelta(kis: Holding[], live: Holding[]): number {
  const value = (hs: Holding[]) => hs.reduce((s, h) => s + h.price * h.qty, 0);
  return value(live) - value(kis);
}

export interface Buyable {
  /** 주문가능현금 */
  cash: number;
  /** 미수 없는 매수 금액 / 수량 - what the window offers */
  amount: number;
  qty: number;
  /** 최대 매수 금액 / 수량 (with margin) - shown, not used for the % buttons */
  maxAmount: number;
  maxQty: number;
}

/** one order of today with a filled quantity (the TR reports an order's fills summed) */
export interface Fill {
  no: string;
  code: string;
  name: string;
  side: OrderSide;
  /** order time, HHMMSS */
  time: string;
  /** filled quantity, average fill price and filled amount */
  qty: number;
  price: number;
  amount: number;
  /** ordered quantity and price (0 = market) */
  ordQty: number;
  ordPrice: number;
}

export interface OrderResult {
  no: string;
  branch: string;
  time: string;
}

// ---- trading allowlist ----

export const TRADE_APIS = ['order_buy', 'order_sell', 'order_rvsecncl', 'psbl_order', 'balance', 'psbl_rvsecncl', 'daily_ccld'] as const;
export type TradeApi = (typeof TRADE_APIS)[number];

interface TradeSpec {
  method: 'GET' | 'POST';
  path: string;
  trId: Record<KisEnv, string>;
}

const T = '/uapi/domestic-stock/v1/trading/';
const TRADE_SPEC: Record<TradeApi, TradeSpec> = {
  order_buy: { method: 'POST', path: `${T}order-cash`, trId: { real: 'TTTC0012U', paper: 'VTTC0012U' } },
  order_sell: { method: 'POST', path: `${T}order-cash`, trId: { real: 'TTTC0011U', paper: 'VTTC0011U' } },
  order_rvsecncl: { method: 'POST', path: `${T}order-rvsecncl`, trId: { real: 'TTTC0013U', paper: 'VTTC0013U' } },
  psbl_order: { method: 'GET', path: `${T}inquire-psbl-order`, trId: { real: 'TTTC8908R', paper: 'VTTC8908R' } },
  balance: { method: 'GET', path: `${T}inquire-balance`, trId: { real: 'TTTC8434R', paper: 'VTTC8434R' } },
  // 정정취소가능주문조회: the real server only (the paper server has no such TR - open orders come from daily_ccld there)
  psbl_rvsecncl: { method: 'GET', path: `${T}inquire-psbl-rvsecncl`, trId: { real: 'TTTC0084R', paper: '' } },
  daily_ccld: { method: 'GET', path: `${T}inquire-daily-ccld`, trId: { real: 'TTTC0081R', paper: 'VTTC0081R' } },
};

export interface TradeEndpoint {
  api: TradeApi;
  method: 'GET' | 'POST';
  path: string;
  trId: string;
}

/** the endpoint of one trading call; anything that is not on the list above throws */
export function tradeEndpoint(api: string, env: KisEnv): TradeEndpoint {
  if (!(TRADE_APIS as readonly string[]).includes(api)) throw new Error(`주문창: 허용되지 않은 API ${api}`);
  const s = TRADE_SPEC[api as TradeApi];
  const trId = s.trId[env];
  if (!trId) throw new Error(`주문창: ${env === 'paper' ? '모의' : '실전'} 서버에 없는 API ${api}`);
  return { api: api as TradeApi, method: s.method, path: s.path, trId };
}

// ---- account number ----

/** "12345678-01", "1234567801" or "12345678 01" -> account; null when it is not 8 + 2 digits */
export function parseAccount(text: string): Account | null {
  const d = String(text || '').replace(/[\s-]/g, '');
  return /^\d{10}$/.test(d) ? { cano: d.slice(0, 8), prod: d.slice(8) } : null;
}

/** "1234****-01" */
export const maskAccount = (a: Account) => `${a.cano.slice(0, 4)}****-${a.prod}`;

// ---- prices ----

/** KRX tick size of a price (the 2023 table, the same for KOSPI and KOSDAQ) */
export function tickSize(price: number): number {
  if (price < 2000) return 1;
  if (price < 5000) return 5;
  if (price < 20000) return 10;
  if (price < 50000) return 50;
  if (price < 200000) return 100;
  if (price < 500000) return 500;
  return 1000;
}

/** [2026-11-30] KRX daily price limits of a base price (previous close): base +/- 30 %, cut to the tick of the resulting price toward
 *  the base (2026-11-27 466100: base 18,210 -> 23,673 -> 상한가 23,650) */
export function priceLimits(base: number, tick: (p: number) => number = tickSize): { up: number; down: number } | null {
  if (!(base > 0)) return null;
  const u = base * 1.3;
  const d = base * 0.7;
  return { up: Math.floor(u / tick(u) + 1e-9) * tick(u), down: Math.ceil(d / tick(d) - 1e-9) * tick(d) };
}

/** [2026-11-30] ETF / ETN tick: 1 won under 2,000, else 5 won */
export const etfTickSize = (p: number) => (p < 2000 ? 1 : 5);

/** [2026-11-30] what a chart's limit band means: stock / ETF price limits (+/-30 %), KOSPI200 futures' first-stage limits (+/-8 %,
 *  0.05 point tick - 2026-11-30 quote: 757.15 -> 817.70 / 696.60), an index's 서킷브레이커 1단계 (-8 % of the previous close; KOSPI /
 *  KOSDAQ, downward only) */
export type LimitRule = 'stock' | 'etf' | 'futures' | 'index';
export function limitsOf(rule: LimitRule, base: number): { up?: number; down?: number } | null {
  if (!(base > 0)) return null;
  if (rule === 'stock') return priceLimits(base);
  if (rule === 'etf') return priceLimits(base, etfTickSize);
  if (rule === 'futures') return { up: Math.round(Math.floor((base * 1.08) / 0.05 + 1e-9) * 5) / 100, down: Math.round(Math.ceil((base * 0.92) / 0.05 - 1e-9) * 5) / 100 };
  return { down: base * 0.92 };
}
export const LIMIT_LABEL: Record<LimitRule, [string, string]> = {
  stock: ['상한가', '하한가'],
  etf: ['상한가', '하한가'],
  futures: ['선물 상한 (+8%)', '선물 하한 (-8%)'],
  index: ['', '서킷브레이커 1단계 (-8%) 이하'],
};

/** [2026-11-30] runs of bars that closed AT the daily limit (상한가 / 하한가 구간). `baseOf(i)` = the base price of bar i's day (null:
 *  unknown, the bar is skipped). A run ends at a bar that is not at the limit or at a change of the base (a new day) */
export function limitRuns(closes: number[], baseOf: (i: number) => number | null, rule: LimitRule = 'stock'): { from: number; to: number; up: boolean; price: number }[] {
  const out: { from: number; to: number; up: boolean; price: number }[] = [];
  let cur: { from: number; to: number; up: boolean; price: number; base: number } | null = null;
  for (let i = 0; i < closes.length; i++) {
    const base = baseOf(i);
    const lim = base ? limitsOf(rule, base) : null;
    const c = closes[i];
    const up = !!lim && lim.up !== undefined && c >= lim.up - 1e-9;
    const down = !!lim && lim.down !== undefined && c <= lim.down + 1e-9;
    if (lim && base && (up || down)) {
      if (cur && cur.up === up && cur.base === base && cur.to === i - 1) cur.to = i;
      else {
        if (cur) out.push({ from: cur.from, to: cur.to, up: cur.up, price: cur.price });
        cur = { from: i, to: i, up, price: (up ? lim.up : lim.down) as number, base };
      }
    } else if (cur) {
      out.push({ from: cur.from, to: cur.to, up: cur.up, price: cur.price });
      cur = null;
    }
  }
  if (cur) out.push({ from: cur.from, to: cur.to, up: cur.up, price: cur.price });
  return out;
}

/** one tick up (dir 1) or down (dir -1) from a price, landing on a valid tick; never below 1 */
export function stepPrice(price: number, dir: 1 | -1): number {
  const p = Math.max(0, Math.round(price) || 0);
  if (dir > 0) {
    const t = tickSize(p);
    return Math.floor(p / t) * t + t;
  }
  const t = tickSize(Math.max(1, p - 1));
  return Math.max(1, Math.ceil(p / t) * t - t);
}

export const onTick = (price: number): boolean => Number.isInteger(price) && price > 0 && price % tickSize(price) === 0;

/** why an order cannot be sent ('' = it can). limits = today's upper / lower price limit when known */
export function orderProblem(o: OrderReq, limits?: { upper?: number; lower?: number }): string {
  if (!/^[0-9A-Z]{6}$/.test(o.code)) return '종목 코드를 확인하세요.';
  if (o.side !== 'buy' && o.side !== 'sell') return '매수 / 매도를 고르세요.';
  if (!ORDER_TYPES.includes(o.type)) return '주문 유형을 고르세요.';
  if (!Number.isInteger(o.qty) || o.qty <= 0) return '수량을 1주 이상의 정수로 입력하세요.';
  if (o.qty > 1_000_000) return '수량이 너무 큽니다 (100만 주 초과).';
  if (!orderNeedsPrice(o.type)) return '';
  if (!Number.isInteger(o.price) || o.price <= 0) return '가격을 입력하세요.';
  if (!onTick(o.price)) return `호가 단위(${tickSize(o.price).toLocaleString('ko-KR')}원)에 맞지 않는 가격입니다.`;
  if (limits?.upper && o.price > limits.upper) return `상한가(${limits.upper.toLocaleString('ko-KR')}원)보다 높은 가격입니다.`;
  if (limits?.lower && o.price < limits.lower) return `하한가(${limits.lower.toLocaleString('ko-KR')}원)보다 낮은 가격입니다.`;
  return '';
}

const ORD_DVSN_MAP: Record<OrderType, string> = {
  limit: '00',
  market: '01',
  cond_limit: '02',
  best_limit: '03',
  ioc_limit: '11',
  fok_limit: '12',
};
const DVSN_TO_TYPE: Record<string, OrderType> = {
  '00': 'limit',
  '01': 'market',
  '02': 'cond_limit',
  '03': 'best_limit',
  '11': 'ioc_limit',
  '12': 'fok_limit',
};

/** ORD_DVSN: 00 지정가, 01 시장가, 02 조건부지정가, 03 최유리지정가, 11 IOC지정가, 12 FOK지정가 */
export const ordDvsn = (t: OrderType): string => ORD_DVSN_MAP[t] || '00';

/** one line a person reads before confirming: "매수 005930 지정가 70,000원 × 10주 = 700,000원" */
export function orderText(o: OrderReq, name?: string): string {
  const won = (n: number) => n.toLocaleString('ko-KR');
  const head = `${o.side === 'buy' ? '매수' : '매도'} ${name ? `${name}(${o.code})` : o.code}`;
  const where = o.venue === 'NXT' ? ' [NXT]' : '';
  const typeKo = ORDER_TYPE_KO[o.type] || '지정가';
  return !orderNeedsPrice(o.type)
    ? `${head} ${typeKo} × ${won(o.qty)}주${where}`
    : `${head} ${typeKo} ${won(o.price)}원 × ${won(o.qty)}주 = ${won(o.price * o.qty)}원${where}`;
}

// ---- request bodies (the exchange of a new order: OrderReq.venue - orderVenue(); a revise / cancel goes to its order's exchange) ----

const VENUE = 'KRX';

export function orderBody(a: Account, o: OrderReq): Record<string, string> {
  return {
    CANO: a.cano,
    ACNT_PRDT_CD: a.prod,
    PDNO: o.code,
    ORD_DVSN: ordDvsn(o.type),
    ORD_QTY: String(o.qty),
    ORD_UNPR: !orderNeedsPrice(o.type) ? '0' : String(o.price),
    EXCG_ID_DVSN_CD: o.venue || VENUE,
    SLL_TYPE: o.side === 'sell' ? '01' : '',
    CNDT_PRIC: '',
  };
}

export interface ReviseReq {
  no: string;
  branch: string;
  /** 'revise' = a new limit price for the whole remaining quantity, 'cancel' = cancel all of it */
  kind: 'revise' | 'cancel';
  type: OrderType;
  price: number;
  /** remaining quantity (sent with QTY_ALL_ORD_YN = Y) */
  qty: number;
  venue?: string;
}

export function reviseBody(a: Account, r: ReviseReq): Record<string, string> {
  return {
    CANO: a.cano,
    ACNT_PRDT_CD: a.prod,
    KRX_FWDG_ORD_ORGNO: r.branch,
    ORGN_ODNO: r.no,
    ORD_DVSN: ordDvsn(r.type),
    RVSE_CNCL_DVSN_CD: r.kind === 'cancel' ? '02' : '01',
    ORD_QTY: String(r.qty),
    ORD_UNPR: r.kind === 'cancel' || !orderNeedsPrice(r.type) ? '0' : String(r.price),
    QTY_ALL_ORD_YN: 'Y',
    EXCG_ID_DVSN_CD: r.venue || VENUE,
  };
}

export function reviseProblem(r: ReviseReq): string {
  if (!r.no) return '주문번호가 없습니다.';
  if (r.kind !== 'revise' && r.kind !== 'cancel') return '정정 / 취소를 고르세요.';
  if (!Number.isInteger(r.qty) || r.qty <= 0) return '정정 / 취소할 잔량이 없습니다.';
  if (r.kind === 'revise') {
    if (r.type !== 'limit') return '정정은 지정가 주문만 할 수 있습니다.';
    if (!Number.isInteger(r.price) || r.price <= 0 || !onTick(r.price)) return '정정 가격을 호가 단위에 맞게 입력하세요.';
  }
  return '';
}

export const psblOrderParams = (a: Account, code: string, type: OrderType, price: number): Record<string, string> => ({
  CANO: a.cano,
  ACNT_PRDT_CD: a.prod,
  PDNO: code,
  ORD_UNPR: orderNeedsPrice(type) ? String(Math.max(0, Math.round(price) || 0)) : '0',
  ORD_DVSN: orderNeedsPrice(type) ? '00' : '01',
  CMA_EVLU_AMT_ICLD_YN: 'N',
  OVRS_ICLD_YN: 'N',
});

export const balanceParams = (a: Account, fk = '', nk = ''): Record<string, string> => ({
  CANO: a.cano,
  ACNT_PRDT_CD: a.prod,
  AFHR_FLPR_YN: 'N',
  OFL_YN: '',
  INQR_DVSN: '02',
  UNPR_DVSN: '01',
  FUND_STTL_ICLD_YN: 'N',
  FNCG_AMT_AUTO_RDPT_YN: 'N',
  PRCS_DVSN: '00',
  CTX_AREA_FK100: fk,
  CTX_AREA_NK100: nk,
});

export const openOrderParams = (a: Account, fk = '', nk = ''): Record<string, string> => ({
  CANO: a.cano,
  ACNT_PRDT_CD: a.prod,
  INQR_DVSN_1: '0',
  INQR_DVSN_2: '0',
  CTX_AREA_FK100: fk,
  CTX_AREA_NK100: nk,
});

/** 주식일별주문체결조회 of one day: ccld '01' = filled orders, '02' = unfilled ones; venue KRX / NXT / SOR / ALL */
export const dailyParams = (a: Account, ymd: string, ccld: '01' | '02', venue = 'KRX', fk = '', nk = ''): Record<string, string> => ({
  CANO: a.cano,
  ACNT_PRDT_CD: a.prod,
  INQR_STRT_DT: ymd,
  INQR_END_DT: ymd,
  SLL_BUY_DVSN_CD: '00',
  PDNO: '',
  CCLD_DVSN: ccld,
  INQR_DVSN: '00',
  INQR_DVSN_3: '00',
  ORD_GNO_BRNO: '',
  ODNO: '',
  INQR_DVSN_1: '',
  CTX_AREA_FK100: fk,
  CTX_AREA_NK100: nk,
  EXCG_ID_DVSN_CD: venue,
});
/** [2026-12-29] a day the fills can be asked for: YYYYMMDD, not in the future, within 90 days (the TR's 3 months); '' = not one */
export function fillsDay(v: unknown, now = Date.now()): string {
  const s = String(v ?? '');
  const m = /^(\d{4})(\d{2})(\d{2})$/.exec(s);
  if (!m) return '';
  const at = Date.UTC(+m[1], +m[2] - 1, +m[3]);
  // a day that does not exist (20261131) would roll over to the next month
  if (new Date(at).toISOString().slice(0, 10).replace(/-/g, '') !== s) return '';
  const age = Math.floor((now + 9 * 3600000) / 86400000) - at / 86400000;
  return age >= 0 && age <= 90 ? s : '';
}
/** paper server: today's unfilled orders through 주식일별주문체결조회 (CCLD_DVSN 02) */
export const dailyOpenParams = (a: Account, ymd: string, fk = '', nk = ''): Record<string, string> => dailyParams(a, ymd, '02', 'KRX', fk, nk);

// ---- answers ----

const num = (v: unknown): number => {
  const n = Number(String(v ?? '').replace(/,/g, ''));
  return Number.isFinite(n) ? n : 0;
};
const str = (v: unknown) => String(v ?? '').trim();
const rows = (v: unknown): Record<string, unknown>[] => (Array.isArray(v) ? (v as Record<string, unknown>[]) : v && typeof v === 'object' ? [v as Record<string, unknown>] : []);

export function toBuyable(output: unknown): Buyable {
  const o = rows(output)[0] || {};
  return { cash: num(o.ord_psbl_cash), amount: num(o.nrcvb_buy_amt), qty: num(o.nrcvb_buy_qty), maxAmount: num(o.max_buy_amt), maxQty: num(o.max_buy_qty) };
}

export function toHoldings(output1: unknown): Holding[] {
  return rows(output1)
    .map((r) => ({
      code: str(r.pdno),
      name: str(r.prdt_name),
      qty: num(r.hldg_qty),
      sellable: num(r.ord_psbl_qty),
      avgPrice: num(r.pchs_avg_pric),
      price: num(r.prpr),
      change: r.bfdy_cprs_icdc === undefined || r.bfdy_cprs_icdc === '' ? undefined : num(r.bfdy_cprs_icdc),
      changePct: r.fltt_rt === undefined || r.fltt_rt === '' ? undefined : num(r.fltt_rt),
      pnl: num(r.evlu_pfls_amt),
      pnlPct: num(r.evlu_pfls_rt),
    }))
    .filter((h) => h.code && h.qty > 0);
}

export function toBalance(output1: unknown, output2: unknown): Balance {
  const s = rows(output2)[0] || {};
  const detail: BalanceDetail = {};
  for (const [k] of BALANCE_FIELDS) if (s[k] !== undefined && str(s[k]) !== '') detail[k] = num(s[k]);
  const b: Balance = { cash: num(s.dnca_tot_amt), cashD2: num(s.prvs_rcdl_excc_amt), total: num(s.tot_evlu_amt), holdings: toHoldings(output1) };
  return Object.keys(detail).length ? { ...b, detail } : b;
}

/** rows of 정정취소가능주문조회 (psbl_qty) or 일별주문체결조회 (rmn_qty) -> open orders, newest first */
export function toOpenOrders(output: unknown): OpenOrder[] {
  return rows(output)
    .map((r) => {
      const qty = num(r.ord_qty);
      const filled = num(r.tot_ccld_qty);
      const remain = r.psbl_qty !== undefined ? num(r.psbl_qty) : r.rmn_qty !== undefined ? num(r.rmn_qty) : Math.max(0, qty - filled);
      return {
        no: str(r.odno),
        branch: str(r.ord_gno_brno),
        code: str(r.pdno),
        name: str(r.prdt_name),
        side: (str(r.sll_buy_dvsn_cd) === '01' ? 'sell' : 'buy') as OrderSide,
        type: (DVSN_TO_TYPE[str(r.ord_dvsn_cd)] || 'limit') as OrderType,
        price: num(r.ord_unpr),
        qty,
        filled,
        remain,
        time: str(r.ord_tmd),
        venue: str(r.excg_id_dvsn_cd) || VENUE,
      };
    })
    .filter((o) => o.no && o.remain > 0)
    .sort((a, b) => (a.time < b.time ? 1 : a.time > b.time ? -1 : 0));
}

/** rows of 일별주문체결조회 -> orders with a filled quantity, newest first (cancelled / unfilled rows dropped) */
export function toFills(output: unknown): Fill[] {
  return rows(output)
    .map((r) => {
      const qty = num(r.tot_ccld_qty);
      const amount = num(r.tot_ccld_amt);
      return {
        no: str(r.odno),
        code: str(r.pdno),
        name: str(r.prdt_name),
        side: (str(r.sll_buy_dvsn_cd) === '01' ? 'sell' : 'buy') as OrderSide,
        time: str(r.ord_tmd),
        qty,
        price: num(r.avg_prvs) || (qty > 0 ? Math.round(amount / qty) : 0),
        amount,
        ordQty: num(r.ord_qty),
        ordPrice: num(r.ord_unpr),
      };
    })
    .filter((f) => f.no && f.qty > 0)
    .sort((a, b) => (a.time < b.time ? 1 : a.time > b.time ? -1 : 0));
}

export function toOrderResult(output: unknown): OrderResult {
  const o = rows(output)[0] || {};
  return { no: str(o.ODNO ?? o.odno), branch: str(o.KRX_FWDG_ORD_ORGNO ?? o.krx_fwdg_ord_orgno), time: str(o.ORD_TMD ?? o.ord_tmd) };
}

/** what the order window knows about the session (main -> renderer; the account number only masked) */
export interface OrderState {
  /** orders can be sent now */
  ready: boolean;
  mode: 'kis' | 'demo' | 'guest' | null;
  env: KisEnv;
  /** masked account ("1234****-01"), '' when none is saved */
  account: string;
  /** why not ready (shown in the window) */
  reason: string;
}
