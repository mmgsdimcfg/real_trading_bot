import { pnlKrw, pnlPct } from './fees';
import { kstToEpoch, ymdDash } from './time';
import type { Trade } from './types';

export const RULE_VARIANTS = ['normal', 'extended'] as const;
export type RuleVariant = (typeof RULE_VARIANTS)[number];
export type RulePaperBooks = Record<RuleVariant, Trade[] | null>;

export function parseRuleReplay(text: string, date: string, variant: RuleVariant): Trade[] {
  const rows: Trade[] = [];
  for (const line of text.split(/\r?\n/)) {
    if (!line.trim()) continue;
    const r = JSON.parse(line);
    const m = /^(\d{4}-\d\d-\d\d)T(\d\d:\d\d:\d\d)/.exec(r.ts);
    const side = String(r.action).toUpperCase();
    if (!m || m[1] !== ymdDash(date) || !/^\d{6}$/.test(r.code) || (side !== 'BUY' && side !== 'SELL')
      || !Number.isFinite(r.price) || !(r.price > 0) || !Number.isInteger(r.qty) || !(r.qty > 0)) continue;
    const gross = side === 'SELL' && Number.isFinite(r.pnl_krw) ? Number(r.pnl_krw) : undefined;
    const buyPrice = gross === undefined ? undefined : r.price - gross / r.qty;
    rows.push({
      code: r.code, name: String(r.name || ''), ts: kstToEpoch(m[1], m[2]), side, price: r.price, qty: r.qty,
      strategy: 'rule', ruleVariant: variant, paper: true, reason: String(r.reason || ''), raw: '',
      buyPrice, pnlKrw: gross, pnlPct: Number.isFinite(r.pnl_pct) ? r.pnl_pct : undefined,
    });
  }
  return rows;
}

export function rulePaperFees(t: Trade, net: boolean): Trade {
  if (!net || t.side !== 'SELL' || !t.buyPrice || t.buyPrice <= 0) return t;
  return { ...t, pnlKrw: pnlKrw(t.buyPrice, t.price, t.qty, true), pnlPct: pnlPct(t.buyPrice, t.price, t.qty, true) };
}
