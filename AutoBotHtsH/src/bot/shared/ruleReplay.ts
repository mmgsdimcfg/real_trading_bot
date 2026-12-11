import { pnlKrw, pnlPct } from './fees';
import { kstToEpoch, ymdDash } from './time';
import type { Trade } from './types';

export const RULE_VARIANTS = ['normal', 'extended'] as const;
export type RuleVariant = (typeof RULE_VARIANTS)[number];
export type RulePaperBooks = Record<RuleVariant, Trade[] | null>;

export function parseRuleReplay(text: string, date: string, variant: RuleVariant, source?: 'live' | 'replay'): Trade[] {
  const rows: Trade[] = [];
  for (const line of text.split(/\r?\n/)) {
    if (!line.trim()) continue;
    let r: Record<string, unknown>;
    try {
      r = JSON.parse(line);
    } catch {
      continue;
    }
    const m = /^(\d{4}-\d\d-\d\d)T(\d\d:\d\d:\d\d)/.exec(String(r.ts || ''));
    const side = String(r.action || '').toUpperCase();
    const price = Number(r.price);
    const qty = Number(r.qty);
    if (!m || m[1] !== ymdDash(date) || !/^\d{6}$/.test(String(r.code || '')) || (side !== 'BUY' && side !== 'SELL')
      || !Number.isFinite(price) || !(price > 0) || !Number.isInteger(qty) || !(qty > 0)) continue;
    const gross = side === 'SELL' && Number.isFinite(r.pnl_krw as number) ? Number(r.pnl_krw) : undefined;
    const rawBuyPrice = Number(r.buy_price);
    const buyPrice = side !== 'SELL'
      ? undefined
      : Number.isFinite(rawBuyPrice) && rawBuyPrice > 0
        ? rawBuyPrice
        : gross === undefined
          ? undefined
          : price - gross / qty;
    const bm = /^(\d{4}-\d\d-\d\d)T(\d\d:\d\d:\d\d)/.exec(String(r.buy_ts || ''));
    const resolvedSource = source ?? (r.source === 'live_paper' ? 'live' : undefined);
    rows.push({
      code: String(r.code), name: String(r.name || ''), ts: kstToEpoch(m[1], m[2]), side, price, qty,
      strategy: 'rule', ruleVariant: variant, paper: true,
      ...(resolvedSource ? { paperSource: resolvedSource } : {}),
      reason: String(r.reason || ''), raw: '',
      buyPrice, buyTs: bm ? kstToEpoch(bm[1], bm[2]) : undefined,
      pnlKrw: gross, pnlPct: Number.isFinite(r.pnl_pct as number) ? Number(r.pnl_pct) : undefined,
    });
  }
  return rows;
}

export function rulePaperFees(t: Trade, net: boolean): Trade {
  if (!net || t.side !== 'SELL' || !t.buyPrice || t.buyPrice <= 0) return t;
  return { ...t, pnlKrw: pnlKrw(t.buyPrice, t.price, t.qty, true), pnlPct: pnlPct(t.buyPrice, t.price, t.qty, true) };
}
