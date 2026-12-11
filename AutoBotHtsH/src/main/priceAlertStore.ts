/*
 * Update log
 * - [2026-12-12] type=feat - Persistent target price alert store in main process (#7)
 */

import { app } from 'electron';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import {
  PRICE_ALERT_MAX,
  evaluatePriceAlerts,
  normalizePriceAlerts,
  type PriceAlertDir,
  type PriceAlertRule,
} from '../shared/priceAlerts';

export class PriceAlertStore {
  private path: string;
  private rules: PriceAlertRule[] = [];
  private seq = 1;

  constructor(private log: (line: string) => void) {
    this.path = join(app.getPath('userData'), 'price-alerts.json');
    this.load();
  }

  private load(): void {
    try {
      if (!existsSync(this.path)) return;
      this.rules = normalizePriceAlerts(JSON.parse(readFileSync(this.path, 'utf8')));
    } catch {
      this.rules = [];
    }
  }

  private save(): void {
    try {
      mkdirSync(dirname(this.path), { recursive: true });
      writeFileSync(this.path, JSON.stringify(this.rules, null, 2), 'utf8');
    } catch (e) {
      this.log(`[price-alert] 저장 실패: ${(e as Error).message}`);
    }
  }

  list(): PriceAlertRule[] {
    return this.rules;
  }

  activeCodes(): string[] {
    return Array.from(new Set(this.rules.filter((r) => r.enabled && !r.triggeredAt).map((r) => r.code)));
  }

  add(req: { code: string; name: string; dir: PriceAlertDir; target: number }): PriceAlertRule[] {
    const code = String(req.code || '').trim();
    const target = Math.round(Number(req.target));
    if (!/^[0-9A-Z]{6}$/.test(code) || !Number.isFinite(target) || target <= 0) {
      throw new Error('종목 코드와 목표 가격을 확인하세요.');
    }
    const rule: PriceAlertRule = {
      id: `pa${Date.now().toString(36)}${this.seq++}`,
      code,
      name: String(req.name || code).slice(0, 40),
      dir: req.dir === 'below' ? 'below' : 'above',
      target,
      enabled: true,
      createdAt: Date.now(),
    };
    this.rules = [rule, ...this.rules].slice(0, PRICE_ALERT_MAX);
    this.save();
    return this.rules;
  }

  remove(id: string): PriceAlertRule[] {
    this.rules = this.rules.filter((r) => r.id !== id);
    this.save();
    return this.rules;
  }

  toggle(id: string, enabled: boolean): PriceAlertRule[] {
    this.rules = this.rules.map((r) =>
      r.id === id ? { ...r, enabled: !!enabled, triggeredAt: enabled ? undefined : r.triggeredAt } : r,
    );
    this.save();
    return this.rules;
  }

  evaluate(prices: Record<string, number>): { rule: PriceAlertRule; price: number }[] {
    const { triggered, next, changed } = evaluatePriceAlerts(this.rules, prices);
    if (changed) {
      this.rules = next;
      this.save();
    }
    return triggered;
  }
}
