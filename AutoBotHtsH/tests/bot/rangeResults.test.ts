/*
 * Update log
 * - [2026-11-27] type=test - shared/rangeResults: a day's results per method and mode, their sum over days, week / month ranges
 */
import { describe, expect, it } from 'vitest';
import { addDays, dayResults, isYmd, periodRange, shiftPeriod, sumResults } from '../../src/bot/shared/rangeResults';
import type { PaperTrade } from '../../src/bot/shared/paper';
import type { Trade } from '../../src/bot/shared/types';

const sell = (strategy: Trade['strategy'], pnlKrw: number, buyPrice = 10000, price = 10000 + pnlKrw / 10, qty = 10): Trade => ({ code: '000001', name: 'X', side: 'SELL', ts: 0, price, qty, reason: 'R', raw: '', pnlKrw, buyPrice, strategy });
const buy = (strategy: Trade['strategy']): Trade => ({ code: '000001', name: 'X', side: 'BUY', ts: 0, price: 10000, qty: 10, reason: '', raw: '', strategy });
const paper = (entry: number, netPct?: number): PaperTrade => ({ code: '000001', group: 'watch', session: 'regular', name: 'X', entryTs: 0, entry, ...(netPct === undefined ? {} : { exitTs: 1, netPct }) });

describe('results of a day and of a range', () => {
  it('real trades per method (gross and net of costs), paper per book sized with the budget', () => {
    const d = dayResults('20261127', [buy('rule'), sell('rule', 1000), buy('vwap'), sell('vwap', -500), sell('vwap', 100)], { edge: [paper(10000, 2), paper(10000, -1), paper(5000)], vwap: null }, 100_000);
    expect(d.real.rule).toMatchObject({ buys: 1, sells: 1, wins: 1, pnlKrw: 1000 });
    expect(d.real.rule.pnlNet).toBeLessThan(1000);
    expect(d.real.vwap).toMatchObject({ buys: 1, sells: 2, wins: 1, pnlKrw: -400, turnover: 299600, unknownAmount: 0 });
    // +100 gross on a 100,000 trade is a loss after commission and sell tax
    expect(d.real.vwap.winsNet).toBe(0);
    expect(d.real.edge).toMatchObject({ buys: 0, sells: 0, pnlKrw: 0 });
    // 10 shares x 10,000: +2% and -1% of 100,000
    // [2026-11-30] no exit price in these rows: the gross figures are the net ones
    expect(d.paper.edge).toEqual({ buys: 3, sells: 2, wins: 1, open: 1, pnlKrw: 1000, pnlGross: 1000, winsGross: 1, turnover: 300000, unknownAmount: 2 });
    expect(d.paper.vwap).toBeNull();
  });

  it('excludes zero-share fills and counts a carried paper position only when it closes', () => {
    const carried = { ...paper(10_000, 2), exit: 10_200, carriedFrom: '20261210' };
    const d = dayResults('20261211', [{ ...buy('rule'), qty: 0 }, sell('rule', 1000)], {
      edge: [paper(200_000, 2), carried], vwap: [],
    }, 100_000);
    expect(d.real.rule).toMatchObject({ buys: 0, sells: 1, turnover: 101_000 });
    expect(d.paper.edge).toMatchObject({ buys: 0, sells: 1, turnover: 102_000, pnlKrw: 2000 });
  });

  it('sums days; a book that could not be read on a day adds nothing; open = the last day', () => {
    const a = dayResults('20261126', [sell('rule', 1000)], { edge: [paper(10000, 2), paper(10000)], vwap: [] }, 100_000);
    const b = dayResults('20261127', [sell('rule', -300), sell('edge', 50)], { edge: null, vwap: [paper(10000, 1), paper(10000)] }, 100_000);
    const s = sumResults([a, b]);
    expect(s.real.rule).toMatchObject({ sells: 2, wins: 1, pnlKrw: 700, turnover: 200700, unknownAmount: 0 });
    expect(s.real.edge).toMatchObject({ sells: 1, pnlKrw: 50 });
    expect(s.paper.edge).toMatchObject({ buys: 2, sells: 1, pnlKrw: 2000, open: 0 });
    expect(s.paper.vwap).toMatchObject({ buys: 2, sells: 1, pnlKrw: 1000, open: 1 });
    expect(sumResults([]).real.vwap.sells).toBe(0);
  });
});

describe('sells without a result field', () => {
  it('prices known: gross and net both come from the prices; nothing known: counted apart', () => {
    const priced: Trade = { code: '000001', name: 'X', side: 'SELL', ts: 0, price: 11000, qty: 1, reason: 'R', raw: '', buyPrice: 10000, strategy: 'vwap' };
    const blank: Trade = { code: '000002', name: 'Y', side: 'SELL', ts: 0, price: 0, qty: 5, reason: 'R', raw: '', strategy: 'vwap' };
    const d = dayResults('20261127', [priced, blank], { edge: null, vwap: null }, 100_000);
    expect(d.real.vwap).toMatchObject({ sells: 2, wins: 1, winsNet: 1, pnlKrw: 1000, unknown: 1 });
    expect(d.real.vwap.pnlNet).toBeGreaterThan(0);
  });
});

describe('periods', () => {
  it('week = Monday - Sunday, month = first - last day', () => {
    expect(periodRange('week', '20261127')).toEqual(['20261123', '20261129']); // a Friday
    expect(periodRange('week', '20261123')).toEqual(['20261123', '20261129']);
    expect(periodRange('week', '20261129')).toEqual(['20261123', '20261129']); // Sunday
    expect(periodRange('month', '20261127')).toEqual(['20261101', '20261130']);
    expect(periodRange('month', '20280215')).toEqual(['20280201', '20280229']);
  });
  it('moves to the previous / next week or month, across a year', () => {
    expect(shiftPeriod('week', '20261127', -1)).toBe('20261120');
    expect(periodRange('month', shiftPeriod('month', '20261231', 1))).toEqual(['20270101', '20270131']);
    expect(periodRange('month', shiftPeriod('month', '20270131', -1))).toEqual(['20261201', '20261231']);
    expect(addDays('20261231', 1)).toBe('20270101');
  });
  it('rejects what is not a real date', () => {
    expect(isYmd('20261127')).toBe(true);
    expect(isYmd('20261131')).toBe(false);
    expect(isYmd('2026-11-27')).toBe(false);
    expect(isYmd('')).toBe(false);
  });
});

describe('CSV of a range', () => {
  it('one row per day and a total; BOM + CRLF; an unread paper book leaves empty cells', async () => {
    const { rangeCsv } = await import('../../src/bot/shared/rangeResults');
    const a = dayResults('20261126', [buy('rule'), sell('rule', 1000)], { edge: [paper(10000, 2)], vwap: null }, 100_000);
    const b = dayResults('20261127', [buy('vwap'), sell('vwap', -500)], { edge: [], vwap: [paper(10000, 1)] }, 100_000);
    const csv = rangeCsv([a, b], false);
    expect(csv.startsWith('\uFEFF날짜,규칙 실제 매수,')).toBe(true);
    const lines = csv.slice(1).trimEnd().split('\r\n');
    expect(lines).toHaveLength(4);
    expect(lines[0].split(',')).toHaveLength(24);
    //            rule       edge     edge paper  vwap       vwap paper  real total
    expect(lines[1]).toBe('2026-11-26,1,1,1,1000,0,0,0,0,1,1,1,2000,0,0,0,0,,,,,1,1,1000');
    expect(lines[2]).toBe('2026-11-27,0,0,0,0,0,0,0,0,0,0,0,0,1,1,0,-500,1,1,1,1000,1,1,-500');
    expect(lines[3]).toBe('합계,1,1,1,1000,0,0,0,0,1,1,1,2000,1,1,0,-500,1,1,1,1000,2,2,500');
    // net of costs: the header says so and the rule profit is smaller
    const net = rangeCsv([a], true).slice(1).split('\r\n');
    expect(net[0]).toContain('규칙 실제 손익(제세금 포함)');
    expect(Number(net[1].split(',')[4])).toBeLessThan(1000);
    expect(rangeCsv([], false).slice(1).trimEnd().split('\r\n')).toHaveLength(1);
  });
});

import { paperDaySum, paperOf, rangeCsv as rangeCsv2 } from '../../src/bot/shared/rangeResults';

describe('[2026-11-30] paper results follow 제세금 포함', () => {
  it('gross = qty x (exit - entry), wins by price; paperOf picks net or gross; CSV too', () => {
    const t = (entry: number, exit: number, netPct: number): PaperTrade => ({ code: '000001', group: 'watch', session: 'regular', name: 'X', entryTs: 0, entry, exitTs: 1, exit, netPct });
    const s = paperDaySum([t(10000, 10050, 0.27), t(10000, 10000, -0.23)], 100_000);
    expect(s).toMatchObject({ pnlKrw: 40, wins: 1, pnlGross: 500, winsGross: 1 });
    expect(paperOf(s, true)).toMatchObject({ pnlKrw: 40, wins: 1, turnover: 400500, unknownAmount: 0 });
    expect(paperOf(s, false)).toMatchObject({ pnlKrw: 500, wins: 1 });
    expect(paperOf(null, true)).toBeNull();
    // a sum stored before the gross fields: net figures either way
    expect(paperOf({ buys: 1, sells: 1, wins: 1, open: 0, pnlKrw: 7 } as unknown as typeof s, false)).toMatchObject({ pnlKrw: 7 });
    const d = { date: '20261130', real: { rule: { buys: 0, sells: 0, wins: 0, pnlKrw: 0, pnlNet: 0, winsNet: 0, unknown: 0, turnover: 0, unknownAmount: 0 }, edge: { buys: 0, sells: 0, wins: 0, pnlKrw: 0, pnlNet: 0, winsNet: 0, unknown: 0, turnover: 0, unknownAmount: 0 }, vwap: { buys: 0, sells: 0, wins: 0, pnlKrw: 0, pnlNet: 0, winsNet: 0, unknown: 0, turnover: 0, unknownAmount: 0 } }, paper: { edge: s, vwap: null } };
    const NL = String.fromCharCode(13, 10);
    expect(rangeCsv2([d], false).split(NL)[1]).toContain(',2,2,1,500,');
    expect(rangeCsv2([d], true).split(NL)[1]).toContain(',2,2,1,40,');
    expect(rangeCsv2([d], true).split(NL)[0]).toContain('Edge AI 가상 손익(가상, 제세금 포함)');
  });
});

import { completedTradeRows } from '../../src/bot/shared/rangeResults';

describe('[2026-12-11] completedTradeRows (매매결과 청산 완료 필터)', () => {
  it('excludes unclosed BUY rows and zero-qty fills while keeping completed SELL fills', () => {
    const rows: Trade[] = [
      { code: '021240', name: '코웨이', side: 'BUY', ts: 1, price: 107500, qty: 5, reason: 'VWAP_gap=+0.10%', raw: '', strategy: 'vwap', paper: true },
      { code: '006120', name: 'SK디스커버리', side: 'BUY', ts: 2, price: 58100, qty: 10, reason: 'VWAP_gap=+0.04%', raw: '', strategy: 'vwap', paper: false },
      { code: '005930', name: '삼성전자', side: 'SELL', ts: 3, price: 71000, qty: 0, reason: 'BAD', raw: '', strategy: 'rule' },
      { code: '053300', name: '한국정보인증', side: 'SELL', ts: 4, price: 9520, qty: 1, buyPrice: 9860, pnlKrw: -340, reason: 'VWAP_SL_2.77PCT', raw: '', strategy: 'vwap' },
      { code: '021240', name: '코웨이', side: 'SELL', ts: 5, price: 107400, qty: 5, buyPrice: 107500, pnlKrw: -500, reason: '시간 경과', raw: '', strategy: 'vwap', paper: true },
    ];
    const done = completedTradeRows(rows);
    expect(done).toHaveLength(2);
    expect(done.map((r) => [r.code, r.side, r.paper])).toEqual([
      ['053300', 'SELL', undefined],
      ['021240', 'SELL', true],
    ]);
  });
});
