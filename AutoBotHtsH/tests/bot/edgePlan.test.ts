import { edgeBookSummaries } from '../../src/bot/shared/paper';
import { describe, expect, it } from 'vitest';
import { edgeKeyUsed, edgePlanRows, edgeSplitResultText, parseEdgePlan, parseSplitPolicy } from '../../src/bot/shared/edgePlan';

const doc = {
  created: '2026-12-31T09:11:33', days: 60, date_range: '20261002~20261230', net_pct: { best: -0.315, normal: -0.455, worst: -0.595 },
  policy: { name: 'x', sl1: 1.2, sl2: 2.4, tp1: 1.2, tp2: 2.5, arm: 1.2, give: 0.6, hold: 60 },
};

describe('Edge AI plan', () => {
  it('shows both paper books, and the smaller tick limit', () => {
    const one = (entries: number) => ({ held: [], open_buys: [], today: { entries, realized: 0, sl_codes: [], unpriced_sells: 0 } });
    expect(edgeBookSummaries({ edge_paper: one(2), edge_paper_1m: one(3) }).map((b) => [b.name, b.s.entries])).toEqual([['60틱봉', 2], ['1분·3분봉', 3]]);
    expect(edgeBookSummaries({ edge_paper: one(2) }).map((b) => b.name)).toEqual([null]);
    const v = (effective: unknown) => ({ effective });
    expect(parseEdgePlan({ values: { EDGE_PAPER_SPLIT_EXIT: v(true), EDGE_PAPER_MAX_TICK_PCT: v(0.1), EDGE_MAX_TICK_PCT: v(0.07) } })?.tickPct).toBe(0.07);
    expect(parseSplitPolicy(JSON.stringify({ ...doc, policy: { ...doc.policy, sl1: 3 } }))).toBeNull();
  });
  it('the detail settings leave out what the plan does not read', () => {
    const keys = ['EDGE_TIME_EXIT', 'EDGE_PAPER_EXIT_TP_PCT', 'EDGE_EXIT_SL_PCT', 'EDGE_LIVE_ORDER_KRW', 'EDGE_ENTRY_START', 'EDGE_PAPER_MAX_TICK_PCT'];
    expect(keys.filter((k) => edgeKeyUsed(k, true))).toEqual(['EDGE_ENTRY_START', 'EDGE_PAPER_MAX_TICK_PCT']);
    expect(keys.filter((k) => edgeKeyUsed(k, false))).toEqual(keys);
  });
  it('reads the server switch; an older server has none', () => {
    const v = (effective: unknown) => ({ effective });
    expect(parseEdgePlan({ values: { EDGE_PAPER_SPLIT_EXIT: v(true), EDGE_PAPER_MAX_TICK_PCT: v(0.1) } })).toEqual({ split: true, tickPct: 0.1 });
    expect(parseEdgePlan({ values: { EDGE_PAPER_SPLIT_EXIT: v(true), EDGE_PAPER_MAX_TICK_PCT: v(0) } })?.tickPct).toBeNull();
    expect(parseEdgePlan({ values: {} })).toBeNull();
    expect(parseEdgePlan(null)).toBeNull();
  });
  it('reads the learned policy and refuses a broken one', () => {
    expect(parseSplitPolicy(JSON.stringify(doc))).toMatchObject({ sl2: 2.4, hold: 60, days: 60, net: { normal: -0.455 } });
    for (const bad of ['', 'null', '{', '{}', JSON.stringify({ policy: { ...doc.policy, sl1: 0 } })]) expect(parseSplitPolicy(bad)).toBeNull();
  });
  it('says what is sold when, and the limits in 만원', () => {
    const rows = Object.fromEntries(edgePlanRows({ split: true, tickPct: 0.1 }, parseSplitPolicy(JSON.stringify(doc)), { order: 1_000_000, entries: 10, loss: 50_000 }));
    expect(rows['손절']).toContain('-1.2%에 절반');
    expect(rows['손절']).toContain('-2.4%에 나머지 전부');
    expect(rows['익절']).toContain('+2.5%에 30%');
    expect(rows['하루 한도']).toBe('기준마다 최대 100만원 x 10회 (변동이 큰 종목은 적게) · 보유 종목이 모두 손절돼도 하루 손실이 5만원 안팎이 되도록만 매수');
    expect(Object.keys(Object.fromEntries(edgePlanRows({ split: true, tickPct: null }, null, {})))).toEqual(['판정 봉', '매수', '청산']);
  });
  it('shows a loss as a loss', () => {
    expect(edgeSplitResultText(parseSplitPolicy(JSON.stringify(doc)))).toBe('좋을 때 -0.32% · 보통 -0.46% · 나쁠 때 -0.59%');
    expect(edgeSplitResultText(null)).toBeNull();
  });
});
