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

export interface RulePaperPosition {
  code: string;
  name: string;
  qty: number;
  buyPrice: number;
  buyTs: number;
  variant: RuleVariant;
  paperSource?: 'live' | 'replay';
}

/** Reconstruct remaining open rule-paper positions from BUY / SELL ledger rows in chronological order. */
export function rulePaperPositions(trades: Trade[]): RulePaperPosition[] {
  const ordered = [...trades].sort((a, b) => a.ts - b.ts);
  const open = new Map<string, RulePaperPosition>();
  for (const t of ordered) {
    const qty = Number(t.qty);
    const price = Number(t.price);
    if (!Number.isFinite(qty) || qty <= 0 || !Number.isFinite(price) || price <= 0) continue;
    const cur = open.get(t.code);
    if (t.side === 'BUY') {
      if (!cur) {
        open.set(t.code, {
          code: t.code,
          name: t.name,
          qty,
          buyPrice: price,
          buyTs: t.ts,
          variant: t.ruleVariant === 'extended' ? 'extended' : 'normal',
          ...(t.paperSource ? { paperSource: t.paperSource } : {}),
        });
      } else {
        const nextQty = cur.qty + qty;
        cur.buyPrice = (cur.buyPrice * cur.qty + price * qty) / nextQty;
        cur.qty = nextQty;
        if (t.name) cur.name = t.name;
      }
    } else if (t.side === 'SELL' && cur) {
      const rem = cur.qty - qty;
      if (rem <= 0) open.delete(t.code);
      else cur.qty = rem;
    }
  }
  return [...open.values()].sort((a, b) => a.buyTs - b.buyTs);
}

export interface RulePaperStatusSymbol {
  code: string;
  name: string;
  price?: number;
  stage: string;
  position: boolean;
  at?: number;
}

export interface RulePaperStatus {
  asof: number;
  date: string;
  variant: RuleVariant;
  closeOnly: boolean;
  open: number;
  entries: number;
  exits: number;
  realizedPnlKrw: number;
  symbols: RulePaperStatusSymbol[];
  /** [2026-12-13, Codex 7th re-review] r033 cannot read the book's ledger now (retried): the holdings / P&L are the last ones read */
  restorePending: boolean;
}

export const RULE_PAPER_STAGE_KO: Record<string, string> = {
  bought: '가상 매수',
  held: '가상 보유 중',
  // [2026-12-13, Codex re-review] r033: another paper book (an earlier 조건값) holds it - this book buys it no more
  held_other_book: '다른 가상 장부 보유 중',
  // [2026-12-13] (Codex review 4) a paper book could not be read (r033 make_runner): no new paper buy until it is read
  entry_hold: '장부 확인 전 신규 매수 보류',
  held_session_off: '보유 중 (세션 외)',
  sold: '가상 청산 완료',
  not_target: '대상 종목 아님',
  outside_session: '매매 시간 밖',
  rejected: '매수 조건 미달',
};

const isoKstToEpoch = (v: unknown): number => {
  const m = /^(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2}:\d{2})/.exec(String(v || ''));
  return m ? kstToEpoch(m[1], m[2]) : NaN;
};

/** Parse rule_<variant>_paper_status_<YYYYMMDD>.json (r033 write_status); returns null when malformed. */
export function parseRulePaperStatus(text: string): RulePaperStatus | null {
  let j: Record<string, unknown>;
  try {
    j = JSON.parse(String(text || ''));
  } catch {
    return null;
  }
  if (!j || typeof j !== 'object' || !Array.isArray(j.symbols)) return null;
  const num = (v: unknown): number | undefined => (typeof v === 'number' && Number.isFinite(v) ? v : undefined);
  const symbols: RulePaperStatusSymbol[] = [];
  for (const raw of j.symbols as Record<string, unknown>[]) {
    const code = String(raw?.code || '').trim();
    if (!/^[0-9A-Z]{6}$/.test(code)) continue;
    const at = isoKstToEpoch(raw.at);
    symbols.push({
      code,
      name: String(raw.name || code),
      price: num(raw.price),
      stage: String(raw.stage || ''),
      position: raw.position === true,
      at: Number.isFinite(at) ? at : undefined,
    });
  }
  return {
    asof: isoKstToEpoch(j.asof),
    date: String(j.date || ''),
    variant: j.variant === 'extended' ? 'extended' : 'normal',
    closeOnly: j.close_only === true,
    open: num(j.open) ?? 0,
    entries: num(j.entries) ?? 0,
    exits: num(j.exits) ?? 0,
    realizedPnlKrw: num(j.realized_pnl_krw) ?? 0,
    symbols,
    restorePending: j.restore_pending === true,
  };
}
