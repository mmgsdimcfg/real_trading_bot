/*
 * Update log
 * - [2026-11-11] type=feat - Trading costs for the "제세금 포함" switch of the trade-results / positions tabs: the bot's own rates
 *   (r001 V2_COMMISSION_PCT per side incl. exchange fees, V2_SELL_TAX_PCT securities transaction tax + rural tax on sells -
 *   r003 uses the same formula for its daily net P&L). The buy_sell log's 수익금액 is gross (price difference x qty), so the
 *   net figure is gross minus these costs
 * - [2026-11-30] type=feat - netTrades(): the day's trades with each SELL's P&L net of the estimated costs (매매 방식 현황 "제세금 포함")
 * - [2026-11-30] type=feat - realizedByCode(): realized P&L per symbol of (netted) trades (종목 보드 / 파이프라인 "제세금 포함")
 * - [2026-12-15] type=feat - breakEvenPrice(): the average price with the costs in (user 2026-12-15: 주문 창 잔고 "제세금 포함" 평균단가) -
 *   the sell price at which the round trip nets 0: avg x (1 + commission) / (1 - commission - sell tax)
 */

/** commission per side, percent of the traded value (KIS non-face-to-face ~0.014% + exchange fees) - r001 V2_COMMISSION_PCT */
export const FEE_COMMISSION_PCT = 0.015;
/** securities transaction tax (+ rural development tax) on sells, percent - r001 V2_SELL_TAX_PCT (2026 rate) */
export const FEE_SELL_TAX_PCT = 0.2;

/** estimated costs of a round trip (KRW): commission on the buy, commission + tax on the sell */
export function tradeCosts(buyPrice: number, sellPrice: number, qty: number): number {
  if (!(buyPrice > 0) || !(sellPrice > 0) || !(qty > 0)) return 0;
  return (buyPrice * qty * FEE_COMMISSION_PCT + sellPrice * qty * (FEE_COMMISSION_PCT + FEE_SELL_TAX_PCT)) / 100;
}

/** the average price with the estimated costs in: selling at it nets 0 after the buy commission and the sell commission + tax */
export function breakEvenPrice(avgPrice: number): number {
  if (!(avgPrice > 0)) return 0;
  return (avgPrice * (1 + FEE_COMMISSION_PCT / 100)) / (1 - (FEE_COMMISSION_PCT + FEE_SELL_TAX_PCT) / 100);
}

/** gross P&L of a position (KRW) */
export const grossPnl = (buyPrice: number, price: number, qty: number): number => (price - buyPrice) * qty;

/** P&L (KRW) with or without the estimated costs */
export function pnlKrw(buyPrice: number, price: number, qty: number, net: boolean): number {
  const g = grossPnl(buyPrice, price, qty);
  return net ? g - tradeCosts(buyPrice, price, qty) : g;
}

/** P&L in percent of the buy amount, with or without the estimated costs */
export function pnlPct(buyPrice: number, price: number, qty: number, net: boolean): number {
  if (!(buyPrice > 0) || !(qty > 0)) return NaN;
  return (pnlKrw(buyPrice, price, qty, net) / (buyPrice * qty)) * 100;
}

/** [2026-11-30] the trades as they are, or (net) every SELL that knows its buy price with pnlKrw / pnlPct net of the estimated costs -
 *  the 보유 현황 formula; a SELL without a buy price keeps the logged gross figure */
export function netTrades<T extends { side: string; price: number; qty: number; buyPrice?: number; pnlKrw?: number; pnlPct?: number }>(trades: T[], net: boolean): T[] {
  if (!net) return trades;
  return trades.map((t) => (t.side === 'SELL' && t.buyPrice && t.buyPrice > 0 && t.price > 0 && t.qty > 0 ? { ...t, pnlKrw: pnlKrw(t.buyPrice, t.price, t.qty, true), pnlPct: pnlPct(t.buyPrice, t.price, t.qty, true) } : t));
}

/** [2026-11-30] realized P&L per symbol: the sum of the SELL trades' pnlKrw (pass netTrades(...) first for net figures) */
export function realizedByCode(trades: { side: string; code: string; pnlKrw?: number }[]): Map<string, number> {
  const m = new Map<string, number>();
  for (const t of trades) if (t.side === 'SELL' && Number.isFinite(t.pnlKrw)) m.set(t.code, (m.get(t.code) || 0) + (t.pnlKrw as number));
  return m;
}

/** label for the switch: "수수료 0.015% x 2 + 거래세 0.20%" */
export const feeLabel = (): string => `수수료 ${FEE_COMMISSION_PCT}% x 2 + 거래세 ${FEE_SELL_TAX_PCT.toFixed(2)}%`;
