import { describe, expect, it } from 'vitest';
import { parseRuleReplay, rulePaperFees } from '../../src/bot/shared/ruleReplay';
import { kstToEpoch } from '../../src/bot/shared/time';

describe('rule paper replay ledgers', () => {
  it('keeps simulated quantities, variant and realized result and excludes zero-share rows', () => {
    const entry = { date: '20261210', code: '005930', name: 'Samsung', action: 'BUY', ts: '2026-12-10T09:03:00', price: 10000, qty: 7 };
    const exit = { ...entry, action: 'SELL', ts: '2026-12-10T09:09:00', price: 10100, pnl_krw: 700, pnl_pct: 1 };
    const contents = [entry, exit, { ...entry, qty: 0 }].map((row) => JSON.stringify(row)).join('\n');
    const fills = parseRuleReplay(contents, '20261210', 'extended');
    expect(fills).toHaveLength(2);
    expect(fills[0]).toMatchObject({ side: 'BUY', ts: kstToEpoch('2026-12-10', '09:03:00'), qty: 7, ruleVariant: 'extended', paper: true });
    expect(fills[1]).toMatchObject({ side: 'SELL', pnlKrw: 700, buyPrice: 10000 });
    expect(rulePaperFees(fills[1], true).pnlKrw).toBeLessThan(700);
    expect(parseRuleReplay(contents, '20261211', 'normal')).toEqual([]);
  });
});
