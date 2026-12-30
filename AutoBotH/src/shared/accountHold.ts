/*
 * Update log
 * - [2026-12-30] type=feat - (user 2026-12-30: 잔고 was right, but the timeline / bot charts missed shares bought by hand and kept sold ones)
 *   the bot screens knew holdings only from the bot's log. The account's own holdings (AutoBotHtsH: the KIS balance the 잔고 window shows;
 *   else r003's last account sync, r016 `holdings`) are now laid over the live day's snapshot. Display only - nothing is judged or ordered
 */
import type { HoldingsDoc, HoldingRow } from './control';
import type { StrategyEvent } from './strategyEvents';
import type { Snapshot, SymbolSummary } from './types';

export interface AccountRow {
  name: string;
  qty: number;
  avg: number;
}
export interface AccountHold {
  /** the account was read at (epoch ms, when it was asked) */
  at: number;
  /** kis = the balance inquiry, bot = r003's account sync */
  src: 'kis' | 'bot';
  rows: Record<string, AccountRow>;
}

/** an account answer older than this says nothing any more (the bot's log alone is shown) */
export const ACCOUNT_MAX_AGE_MS = 300_000;
/** a record written this shortly before the account was read may not be in the balance yet */
export const ACCOUNT_GRACE_MS = 10_000;

/** rows with shares only; two rows of one code (cash / credit) are added up */
export function accountHold(src: AccountHold['src'], at: number, list: { code: string; name?: string; qty: number; avg: number }[]): AccountHold {
  const rows: Record<string, AccountRow> = {};
  for (const h of list) {
    if (!(h.qty > 0)) continue;
    const o = rows[h.code];
    const qty = (o?.qty || 0) + h.qty;
    rows[h.code] = { name: h.name || o?.name || '', qty, avg: o ? (o.avg * o.qty + h.avg * h.qty) / qty : h.avg };
  }
  return { at, src, rows };
}

/** r016 `holdings` as an account answer; null when it is not today's or too old */
export function accountFromDoc(doc: HoldingsDoc | null | undefined, day: string, now: number): AccountHold | null {
  if (!doc?.ok || !doc.available || doc.date !== day || typeof doc.age_seconds !== 'number') return null;
  if (doc.age_seconds * 1000 > ACCOUNT_MAX_AGE_MS) return null;
  return accountHold('bot', now - doc.age_seconds * 1000, doc.holdings.map((h) => ({ code: h.code, name: h.name, qty: h.qty, avg: h.avg_price })));
}

/** the account's shares of a symbol: undefined = the account is not known, null = none held */
export function accountRow(snap: Pick<Snapshot, 'account'> | null | undefined, code: string | null | undefined): AccountRow | null | undefined {
  if (!snap?.account || !code) return undefined;
  return snap.account.rows[code] || null;
}

/** a method's last real-order hold check against the account: gone when nothing is held any more, never more shares than the account's */
export function fitHolding(h: StrategyEvent | undefined, account: AccountHold | undefined): StrategyEvent | undefined {
  if (!h || !account || h.mode !== 'live' || h.ts + ACCOUNT_GRACE_MS > account.at) return h;
  const row = account.rows[h.code];
  if (!row) return undefined;
  return h.qty !== undefined && h.qty > row.qty ? { ...h, qty: row.qty } : h;
}

function fitSymbol(s: SymbolSummary, account: AccountHold): SymbolSummary {
  const row = account.rows[s.code];
  const out: SymbolSummary = { ...s };
  if (s.position && s.position.buyTs + ACCOUNT_GRACE_MS <= account.at) {
    if (!row) out.position = undefined;
    else if (s.position.qty > row.qty) out.position = { ...s.position, qty: row.qty };
  }
  if (!row) out.held = undefined;
  else if (!out.position && !out.held) out.held = 'manual';
  if (s.side) {
    out.side = { ...s.side };
    for (const k of Object.keys(s.side) as (keyof typeof s.side)[]) {
      const v = s.side[k];
      if (!v?.holding) continue;
      const holding = fitHolding(v.holding, account);
      if (holding !== v.holding) out.side[k] = { ...v, holding, ...(holding ? {} : { exitAt: undefined }) };
    }
  }
  return out;
}

/** the live day's snapshot with the account laid over it (`raw` itself when the account is not known / too old) */
export function withAccount(raw: Snapshot, account: AccountHold | null, now: number): Snapshot {
  if (!account || now - account.at > ACCOUNT_MAX_AGE_MS) return raw;
  return { ...raw, account, symbols: raw.symbols.map((s) => fitSymbol(s, account)) };
}

/** 보유 현황: r003's rows (whose shares they are) at the newer balance; shares the bot's file does not know yet count as bought by hand */
export function mergeHoldings(list: HoldingRow[], account: AccountHold | undefined): HoldingRow[] {
  if (!account || account.src !== 'kis') return list;
  const old = new Map(list.map((h) => [h.code, h]));
  return Object.entries(account.rows).map(([code, r]) => {
    const o = old.get(code);
    const bot = Math.min(o?.bot_qty || 0, r.qty);
    return {
      ...(o || { current_price: 0, buy_time: null, bought_today: false }),
      code,
      name: o?.name || r.name,
      qty: r.qty,
      bot_qty: bot,
      manual_qty: r.qty - bot,
      avg_price: r.avg,
    };
  });
}
