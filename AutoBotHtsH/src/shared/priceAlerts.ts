/*
 * Update log
 * - [2026-12-12] type=feat - Pure target price alert rules & one-shot evaluator (notification only, no auto-order) (#7)
 */

export type PriceAlertDir = 'above' | 'below';

export interface PriceAlertRule {
  id: string;
  code: string;
  name: string;
  dir: PriceAlertDir;
  target: number;
  enabled: boolean;
  triggeredAt?: number;
  createdAt: number;
}

export const PRICE_ALERT_MAX = 50;

export function normalizePriceAlerts(raw: unknown): PriceAlertRule[] {
  if (!Array.isArray(raw)) return [];
  const out: PriceAlertRule[] = [];
  for (const item of raw) {
    if (!item || typeof item !== 'object') continue;
    const r = item as Record<string, unknown>;
    const code = String(r.code || '').trim();
    const id = String(r.id || '').trim();
    const target = Number(r.target);
    if (!id || !/^[0-9A-Z]{6}$/.test(code) || !Number.isFinite(target) || target <= 0) continue;
    const dir: PriceAlertDir = r.dir === 'below' ? 'below' : 'above';
    const createdAt = Number(r.createdAt);
    const triggeredAt = r.triggeredAt !== undefined ? Number(r.triggeredAt) : undefined;
    out.push({
      id,
      code,
      name: String(r.name || code).slice(0, 40),
      dir,
      target: Math.round(target),
      enabled: typeof r.enabled === 'boolean' ? r.enabled : true,
      ...(triggeredAt && Number.isFinite(triggeredAt) ? { triggeredAt } : {}),
      createdAt: Number.isFinite(createdAt) && createdAt > 0 ? createdAt : Date.now(),
    });
    if (out.length >= PRICE_ALERT_MAX) break;
  }
  return out;
}

export function evaluatePriceAlerts(
  rules: PriceAlertRule[],
  prices: Record<string, number>,
  now = Date.now(),
): { triggered: { rule: PriceAlertRule; price: number }[]; next: PriceAlertRule[]; changed: boolean } {
  const triggered: { rule: PriceAlertRule; price: number }[] = [];
  let changed = false;
  const next = rules.map((r) => {
    if (!r.enabled || r.triggeredAt) return r;
    const px = prices[r.code];
    if (!Number.isFinite(px) || px <= 0) return r;
    const hit = r.dir === 'above' ? px >= r.target : px <= r.target;
    if (!hit) return r;
    changed = true;
    const updated: PriceAlertRule = { ...r, enabled: false, triggeredAt: now };
    triggered.push({ rule: updated, price: Math.round(px) });
    return updated;
  });
  return { triggered, next, changed };
}
