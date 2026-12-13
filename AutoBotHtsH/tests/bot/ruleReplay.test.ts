import { describe, expect, it } from 'vitest';
import { RULE_PAPER_STAGE_KO, parseRulePaperStatus, parseRuleReplay, rulePaperFees, rulePaperPositions } from '../../src/bot/shared/ruleReplay';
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

  it('reads buy_price, buy_ts, and paperSource from live/replay rule paper records and skips malformed lines', () => {
    const liveExit = {
      date: '20261211', code: '005930', name: 'Samsung', action: 'SELL',
      ts: '2026-12-11T10:15:00', price: 10200, qty: 5, buy_price: 10000, buy_ts: '2026-12-11T09:10:00',
      pnl_krw: 1000, pnl_pct: 2.0, reason: 'HARD_STOP_OR_TP', source: 'live_paper',
    };
    const raw = `${JSON.stringify(liveExit)}\n{truncated-line\n`;
    const fills = parseRuleReplay(raw, '20261211', 'normal');
    expect(fills).toHaveLength(1);
    expect(fills[0]).toMatchObject({
      side: 'SELL',
      buyPrice: 10000,
      buyTs: kstToEpoch('2026-12-11', '09:10:00'),
      ruleVariant: 'normal',
      paper: true,
      paperSource: 'live',
    });
    expect(parseRuleReplay(raw, '20261211', 'normal', 'replay')[0].paperSource).toBe('replay');
  });

  it('tracks open rule paper positions with weighted average cost and parses rule status JSON', () => {
    const ledger = [
      { date: '20261211', code: '005930', name: '삼성전자', action: 'BUY', ts: '2026-12-11T09:10:00', price: 10000, qty: 4 },
      { date: '20261211', code: '005930', name: '삼성전자', action: 'BUY', ts: '2026-12-11T09:13:00', price: 10300, qty: 4 },
      { date: '20261211', code: '005930', name: '삼성전자', action: 'SELL', ts: '2026-12-11T09:20:00', price: 10500, qty: 3, pnl_krw: 1050 },
      { date: '20261211', code: '000660', name: 'SK하이닉스', action: 'BUY', ts: '2026-12-11T09:15:00', price: 200000, qty: 2 },
      { date: '20261211', code: '000660', name: 'SK하이닉스', action: 'SELL', ts: '2026-12-11T09:25:00', price: 199000, qty: 2, pnl_krw: -2000 },
    ].map((x) => JSON.stringify(x)).join('\n');
    const fills = parseRuleReplay(ledger, '20261211', 'normal', 'live');
    const open = rulePaperPositions(fills);
    expect(open).toHaveLength(1);
    expect(open[0]).toMatchObject({ code: '005930', qty: 5, buyPrice: 10150, variant: 'normal', paperSource: 'live' });

    const st = parseRulePaperStatus(JSON.stringify({
      asof: '2026-12-11T09:25:10',
      date: '20261211',
      variant: 'extended',
      close_only: true,
      open: 1,
      entries: 2,
      exits: 1,
      realized_pnl_krw: 1050,
      symbols: [{ code: '005930', name: '삼성전자', price: 10400, stage: 'held', position: true, at: '2026-12-11T09:25:00' }],
    }));
    expect(st).toMatchObject({ date: '20261211', variant: 'extended', closeOnly: true, open: 1, entries: 2, exits: 1, realizedPnlKrw: 1050 });
    expect(st?.symbols[0]).toMatchObject({ code: '005930', price: 10400, stage: 'held', position: true });
    expect(parseRulePaperStatus('not-json')).toBeNull();
  });
});

describe('[2026-12-13] rule paper stages', () => {
  it('names a symbol another paper book holds (r033 held_other_book) apart from a holding of this book', () => {
    expect(RULE_PAPER_STAGE_KO.held_other_book).toBe('다른 가상 장부 보유 중');
    expect(RULE_PAPER_STAGE_KO.held_other_book).not.toBe(RULE_PAPER_STAGE_KO.held);
    expect(RULE_PAPER_STAGE_KO.entry_hold).toBe('장부 확인 전 신규 매수 보류');
  });
});
