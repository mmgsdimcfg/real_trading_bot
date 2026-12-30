/*
 * Update log
 * - [2026-11-12] type=test - paper trading file parsing (ENTRY / EXIT pairing, open trades, broken lines), day summary, the
 *   trade mode choice (server values -> one of three choices and back), the edge mode's log reasons mapped to its
 *   conditions, and the [EDGE ONLY] paper lines not counted as unknown
 * - [2026-11-19] type=test - paper status file (parsePaperStatus / sortStatusRows) on the exact text r022 writes
 * - [2026-11-19] type=test - group of a trade: "collector" (tick collector symbols), anything else / missing = "watch"
 */

import { describe, expect, it } from 'vitest';
import { PAPER_KEY, PAPER_STAGE_KO, STRATEGY_KEY, paperOpenPct, paperSummary, parseModes, parsePaperLines, parsePaperMode, parsePaperStatus, sortStatusRows, tradeModeChanges, tradeModeOf } from '../src/shared/paper';
import { classify, IGNORED_TAGS } from '../src/shared/mapping';
import { edgeProbAt, probBuckets } from '../src/shared/paper';

const kst = (hms: string) => Date.parse(`2026-11-12T${hms}+09:00`);
const entry = (ts: string, code: string, extra: object = {}) =>
  JSON.stringify({ event: 'ENTRY', ts: `2026-11-12T${ts}`, code, name: `n${code}`, entry: 10310, price: 10300, prob: 0.6, threshold: 0.45, trigger: 'T', tp_px: 10516.2, sl_px: 10134.73, horizon: 60, ...extra });
const exit = (ts: string, code: string, reason: string, net: number, px = 10516.2) =>
  JSON.stringify({ event: 'EXIT', ts: `2026-11-12T${ts}`, code, reason, entry: 10310, exit: px, net_pct: net, held_min: 12.4 });

describe('paper trade file', () => {
  const text = [entry('09:30:05', '000001'), entry('09:31:00', '000002'), exit('09:42:30', '000001', 'tp', 1.77), '{broken', '', entry('10:10:00', '000001'), exit('11:10:01', '000002', 'time', -0.4, 10290)].join('\n');

  it('pairs an EXIT with the open trade of its code; later entries of the same code are new trades', () => {
    const t = parsePaperLines(text);
    expect(t.map((x) => [x.code, x.entryTs, x.reason ?? 'open'])).toEqual([
      ['000001', kst('09:30:05'), 'tp'],
      ['000002', kst('09:31:00'), 'time'],
      ['000001', kst('10:10:00'), 'open'],
    ]);
    expect(t[0]).toMatchObject({ name: 'n000001', entry: 10310, prob: 0.6, threshold: 0.45, tpPx: 10516.2, slPx: 10134.73, horizon: 60, exit: 10516.2, netPct: 1.77, heldMin: 12.4, exitTs: kst('09:42:30') });
  });

  it('group: collector records are tagged, the others (and old records) are watch', () => {
    const t = parsePaperLines([entry('09:30:05', '000001'), entry('09:31:00', '000003', { group: 'collector' }), entry('09:32:00', '000004', { group: 'x' })].join('\n'));
    expect(t.map((x) => x.group)).toEqual(['watch', 'collector', 'watch']);
  });

  it('summary counts closed trades only', () => {
    const s = paperSummary(parsePaperLines(text));
    expect(s).toMatchObject({ closed: 2, open: 1, wins: 1, winRate: 0.5, byReason: { tp: 1, time: 1 } });
    expect(s.sumPct).toBeCloseTo(1.37);
    expect(s.meanPct).toBeCloseTo(0.685);
    expect(paperSummary([])).toMatchObject({ closed: 0, open: 0, meanPct: 0, winRate: 0 });
  });

  it('ignores an EXIT without an entry, rows without a time or code, and an empty file', () => {
    expect(parsePaperLines(exit('09:42:30', '000009', 'sl', -2))).toEqual([]);
    expect(parsePaperLines(JSON.stringify({ event: 'ENTRY', code: '000001', entry: 1 }))).toEqual([]);
    expect(parsePaperLines('')).toEqual([]);
  });

  it('unrealized % of an open trade', () => {
    const t = parsePaperLines(entry('09:30:05', '000001'))[0];
    expect(paperOpenPct(t, 10413.1)).toBeCloseTo(1.0);
    expect(paperOpenPct(t, undefined)).toBeUndefined();
  });
});

describe('trade mode', () => {
  const get = (strategy: string, paper: string | null, running: [string | null, string | null] = [null, null]) => ({
    values: {
      [STRATEGY_KEY]: { base: 'normal', effective: strategy, running: running[0], pending: false },
      ...(paper === null ? {} : { [PAPER_KEY]: { base: 'off', effective: paper, running: running[1], pending: true } }),
    },
    unknown: paper === null ? [PAPER_KEY] : [],
  });

  it('parses both keys; a server without the paper key reports only the strategy', () => {
    expect(parseModes(get('normal', 'paper', ['normal', 'off']))).toEqual({
      strategy: { effective: 'normal', running: 'normal', pending: false },
      paper: { effective: 'paper', running: 'off', pending: true },
    });
    const old = parseModes(get('normal', null));
    expect(old.paper).toBeNull();
    expect(old.strategy?.effective).toBe('normal');
    expect(parsePaperMode({ values: {} })).toBeNull();
    expect(parseModes(null)).toEqual({ strategy: null, paper: null });
  });

  it('three choices from the two server values', () => {
    expect(tradeModeOf('normal', 'off')).toBe('rules');
    expect(tradeModeOf('normal', 'paper')).toBe('rules+paper');
    expect(tradeModeOf('edge', 'off')).toBe('edge');
    expect(tradeModeOf('edge', 'paper')).toBe('edge'); // the bot skips the paper runner in edge mode
    expect(tradeModeOf('basic', 'paper')).toBe('other');
    expect(tradeModeOf(undefined, undefined)).toBe('other');
  });

  it('a choice sets both keys, and reading them back gives the same choice', () => {
    for (const m of ['rules', 'rules+paper', 'edge'] as const) {
      const c = tradeModeChanges(m)!;
      expect(Object.keys(c).sort()).toEqual([PAPER_KEY, STRATEGY_KEY].sort());
      expect(tradeModeOf(c[STRATEGY_KEY], c[PAPER_KEY])).toBe(m);
    }
    expect(tradeModeChanges('edge')).toEqual({ TRADING_STRATEGY_MODE: 'edge', EDGE_ONLY_MODE: 'off' });
    expect(tradeModeChanges('other')).toBeNull();
  });
});

describe('edge mode log lines', () => {
  it('reject reasons of the Edge AI signal map to the trigger condition', () => {
    for (const body of ['EDGE_SIGNAL_LOW_PROB_p=0.400_LT_0.450 | 1MIN_BB_MID_GOLDEN_CROSS_LOOKBACK', 'EDGE_SIGNAL_NO_TRIGGER | NO_CROSS', 'EDGE_SIGNAL_REGULAR_SESSION_ONLY']) {
      const r = classify('REJECT', body);
      expect(r.kind).toBe('event');
      if (r.kind === 'event') expect([r.ev.side, r.ev.condKey, r.ev.result]).toEqual(['buy', '_009', 'fail']);
    }
    // the normal-mode filter keeps its own condition
    const normal = classify('REJECT', 'EDGE_AI_LOW_PROB_p=0.300_LT_0.320');
    expect(normal.kind === 'event' && normal.ev.condKey).toBe('_020');
  });

  it('sell triggers map to the edge sell conditions', () => {
    const cases: [string, string][] = [
      ['EDGE_TP_2.0PCT | qty=7/7 price=10,200 entry=10,000 pnl=2.00% peak=2.00%', '_010'],
      ['EDGE_SL_1.7PCT | qty=7/7 price=9,830 entry=10,000 pnl=-1.70% peak=0.10%', '_011'],
      ['EDGE_TIME_60MIN | qty=7/7 price=10,050 entry=10,000 pnl=0.50% peak=0.90% held=60min', '_012'],
    ];
    for (const [body, key] of cases) {
      const r = classify('SELL TRIGGER', body);
      expect(r.kind === 'event' && [r.ev.side, r.ev.condKey, r.ev.result]).toEqual(['sell', key, 'pass']);
    }
  });

  it('paper trading lines are a known tag', () => {
    expect(IGNORED_TAGS.has('EDGE ONLY')).toBe(true);
    expect(classify('EDGE ONLY', 'PAPER BUY 10,310 p=0.600').kind).toBe('ignore');
  });
});

describe('automatic sell mode (AUTO_SELL_MODE)', () => {
  it('reads the server value and falls back to all', async () => {
    const { AUTO_SELL_KEY, autoSellOf, parseAutoSell } = await import('../src/shared/paper');
    const data = { values: { [AUTO_SELL_KEY]: { effective: 'STOP_ONLY', running: 'all', pending: true } } };
    expect(parseAutoSell(data)).toEqual({ effective: 'stop_only', running: 'all', pending: true });
    expect(parseAutoSell({ values: {} })).toBeNull(); // older server code
    expect(autoSellOf('stop_only')).toBe('stop_only');
    expect(autoSellOf('off')).toBe('off');
    expect(autoSellOf('all')).toBe('all');
    expect(autoSellOf('typo')).toBe('all'); // the bot treats an unknown value as all
    expect(autoSellOf(undefined)).toBe('all');
  });

  it('maps the new log reasons to their conditions', () => {
    const of = (tag: string, rest: string) => {
      const out = classify(tag, rest);
      return out.kind === 'event' ? [out.ev.condKey, out.ev.result] : [out.kind];
    };
    expect(of('REJECT', 'GC_VOL_LOW_1MIN_ATR_0.310%_LT_0.500% | GATES a')).toEqual(['_012', 'fail']);
    expect(of('REJECT', 'GC_VOL_1MIN_ATR_UNAVAILABLE | GATES a')).toEqual(['_012', 'fail']);
    expect(of('SELL TRIGGER', 'NET_STOP_LOSS_2.0PCT | price=9,822 entry=10,000 pnl=-1.78% net=-2.01%')).toEqual(['_004', 'pass']);
    expect(of('SELL TRIGGER', 'ADAPTIVE_TP1_NORMAL_2.0PCT | qty=40/100 price=10,200')).toEqual(['_010', 'pass']);
    expect(of('SELL TRIGGER', 'ADAPTIVE_STOP_INITIAL_-1.50PCT | qty=100/100')).toEqual(['_010', 'pass']);
    expect(IGNORED_TAGS.has('AUTO SELL')).toBe(true);
    expect(IGNORED_TAGS.has('EXIT ENGINE')).toBe(true);
    expect(IGNORED_TAGS.has('ENTRY ENGINE')).toBe(true);
    expect(IGNORED_TAGS.has('ENTRY LAT')).toBe(true);
    expect(classify('REENTRY PNL', '125490_한라캐스트 | last_exit_profit=False limit=10 used=1').kind).toBe('ignore');
  });
});

describe('Edge AI model meta (current_meta.json)', () => {
  it('summarises the new-label model', async () => {
    const { parseEdgeMeta, edgeLabelKo } = await import('../src/shared/paper');
    const meta = {
      model_id: '20261112_165714', created: '2026-11-12T16:57:14', threshold: 0.3388, promoted: false, dataset: 'v2_tp2_sl1.77_h400_0e91bb',
      n_days: 89, train_range: '20260814~20261111', label: { tp: 2, sl: 1.77, horizon: 400, slip_ticks: 1, target: 'y_tp' },
      promotion: { auc_oos: 0.718, base: { n: 244054, mean_net: -0.5636 }, kept: { n: 47583, mean_net: -0.586 },
        run_base: { n: 244054, tp2: 0.196, tp3: 0.112, tp5: 0.042, stopped: 0.326 }, run_kept: { n: 47583, tp2: 0.355, tp3: 0.241, tp5: 0.111, stopped: 0.592 } },
    };
    const m = parseEdgeMeta(JSON.stringify(meta))!;
    expect([m.modelId, m.threshold, m.promoted, m.target, m.nDays, m.aucOos]).toEqual(['20261112_165714', 0.3388, false, 'y_tp', 89, 0.718]);
    expect(m.kept).toEqual({ n: 47583, meanNet: -0.586 });
    expect(m.runKept).toEqual({ tp2: 0.355, tp3: 0.241, tp5: 0.111, stopped: 0.592 });
    expect(edgeLabelKo(m)).toBe('손절(-1.77%) 전에 +2% 도달');
  });

  it('reads an older meta without target / run-up stats and rejects other text', async () => {
    const { parseEdgeMeta, edgeLabelKo } = await import('../src/shared/paper');
    const m = parseEdgeMeta(JSON.stringify({ model_id: '20261111_222939', threshold: 0.52, promoted: true, label: { tp: 2, sl: 1.7, horizon: 60 }, promotion: {} }))!;
    expect([m.target, m.promoted, m.runKept, m.kept, m.aucOos]).toEqual(['y', true, null, null, null]);
    expect(edgeLabelKo(m)).toBe('+2% / -1.7% / 60분 순손익 > 0');
    expect(parseEdgeMeta('{broken')).toBeNull();
    expect(parseEdgeMeta('{"threshold":0.5}')).toBeNull();
  });
});

describe('paper status file (server r022 edge_only_status_<date>.json)', () => {
  // the exact text r022 write_status produced in a test run
  const text =
    '{"asof": "2026-11-12T09:30:06", "date": "20261112", "model_id": "test", "threshold": 0.45, "label": {"tp": 2.0, "sl": 1.7, "horizon": 60.0}, "entry_window": ["09:05", "14:50"], "force_exit": "15:15", "groups": {"watch": {"open": 1, "max_positions": 3, "entries": 1, "max_entries": 10, "enabled": true}, "collector": {"open": 0, "max_positions": 5, "entries": 0, "max_entries": 20, "enabled": true}}, "symbols": [{"code": "000001", "name": "가", "group": "watch", "price": 10300.0, "bar": "09:30", "bars": 30, "stage": "bought", "prob": 0.6, "at": "2026-11-12T09:30:05", "position": {"entry": 10310.0, "tp": 10516.2, "sl": 10134.73, "ts": "2026-11-12T09:30:05", "prob": 0.6}}, {"code": "000002", "name": "나", "group": "collector", "price": 9000.0, "bar": "09:30", "bars": 30, "stage": "below_mid", "prob": null, "at": "2026-11-12T09:30:05"}]}';

  it('parses groups, symbols, stages and the open position', () => {
    const s = parsePaperStatus(text)!;
    expect(s.asof).toBe(kst('09:30:06'));
    expect(s.threshold).toBe(0.45);
    expect(s.entryWindow).toEqual(['09:05', '14:50']);
    expect(s.groups.watch).toEqual({ open: 1, maxPositions: 3, entries: 1, maxEntries: 10, enabled: true });
    expect(s.groups.collector.maxEntries).toBe(20);
    expect(s.symbols.map((x) => [x.code, x.group, x.stage, x.prob])).toEqual([
      ['000001', 'watch', 'bought', 0.6],
      ['000002', 'collector', 'below_mid', undefined],
    ]);
    expect(s.symbols[0].position).toMatchObject({ entry: 10310, tp: 10516.2, ts: kst('09:30:05') });
    expect(PAPER_STAGE_KO.below_mid).toContain('BB');
    expect(s.logOnly).toBe(false);
    // [2026-11-20] log-only server (EDGE_ONLY_LOG_ONLY)
    expect(parsePaperStatus(text.replace('"date": "20261112",', '"date": "20261112", "log_only": true,'))!.logOnly).toBe(true);
    expect(PAPER_STAGE_KO.candidate).toContain('후보');
  });

  it('held first, then by probability; broken text is null', () => {
    const s = parsePaperStatus(text)!;
    const rows = sortStatusRows([{ ...s.symbols[1], prob: 0.9 }, s.symbols[0], { ...s.symbols[1], code: '000003', prob: 0.2 }]);
    expect(rows.map((x) => x.code)).toEqual(['000001', '000002', '000003']);
    expect(parsePaperStatus('{bad')).toBeNull();
    expect(parsePaperStatus('{"symbols": 1}')).toBeNull();
  });
});

import { paperEval, paperTradesFor } from '../src/shared/paper';
import { pnlKrw as feeKrw } from '../src/shared/fees';

describe('[2026-11-30] 가상 매매 제세금 포함', () => {
  const t = (entry: number, exit: number | undefined, netPct: number | undefined) => ({ code: '000001', group: 'watch' as const, session: 'regular' as const, name: 'X', entryTs: 0, entry, ...(exit === undefined ? {} : { exitTs: 1, exit, netPct }) });
  it('on: as logged; off: closed trades before costs, an exit-less close keeps its net figure, open trades untouched', () => {
    const list = [t(10000, 10100, 0.77), t(10000, undefined, undefined), { ...t(10000, 1, -0.2), exit: undefined }];
    expect(paperTradesFor(list, true)).toBe(list);
    const g = paperTradesFor(list, false);
    expect(g[0].netPct).toBeCloseTo(1, 9);
    expect(g[1]).toBe(list[1]);
    expect(g[2].netPct).toBe(-0.2);
  });
  it('open position: gross, or net of the costs of selling now (the 보유 현황 rule)', () => {
    expect(paperEval(10000, 10100, 100_000, false)).toEqual({ pct: 1.0000000000000009, krw: 1000 });
    const n = paperEval(10000, 10100, 100_000, true)!;
    expect(n.krw).toBeCloseTo(feeKrw(10000, 10100, 10, true), 9);
    expect(n.krw).toBeLessThan(1000);
    expect(paperEval(undefined, 10100, 100_000, true)).toBeNull();
    expect(paperEval(10000, 0, 100_000, false)).toBeNull();
  });
});

// [2026-12-12] (user) Edge AI paper trailing exits: TRAIL_START / PARTIAL are skipped, the EXIT carries the half sold before
describe('paper trailing exits', () => {
  it('reads the partial sell from the EXIT and ignores the trail records', async () => {
    const { parsePaperLines: parse, trailRuleText, PAPER_EXIT_KO } = await import('../src/shared/paper');
    const lines = [
      { event: 'ENTRY', ts: '2026-12-14T09:30:05', code: '010060', name: 'x', entry: 10310, tp_px: 10516.2, sl_px: 10134.7, trail: { sl_pct: 1.7 } },
      { event: 'TRAIL_START', ts: '2026-12-14T09:40:05', code: '010060', price: 10600 },
      { event: 'PARTIAL', ts: '2026-12-14T09:40:50', code: '010060', px: 10680, frac: 0.5, net_pct: 3.3 },
      { event: 'EXIT', ts: '2026-12-14T09:41:20', code: '010060', reason: 'trail', entry: 10310, exit: 10630, exit_last: 10580, net_pct: 2.85, partial: { px: 10680, frac: 0.5 } },
    ].map((r) => JSON.stringify(r)).join('\n');
    const t = parse(lines);
    expect(t).toHaveLength(1);
    expect(t[0].exit).toBe(10630);
    expect(t[0].partial).toEqual({ px: 10680, frac: 0.5, ts: NaN });
    expect(PAPER_EXIT_KO[t[0].reason!]).toBe('트레일링 익절');
    expect(trailRuleText({ sl_pct: 1.7, start_pct: 2, trail_pct: 1, frac: 0.5, step2_pct: 0.8 })).toBe(
      '손절 -1.7% · +2% 넘으면 고점 -1%에 50% 익절, 잔량 -0.8% / 새 고점 -1%',
    );
    expect(trailRuleText(null)).toBeNull();
    expect(trailRuleText({ sl_pct: 1.7 } as never)).toBeNull();
  });

  // [2026-12-12 Codex] an open position with its half sold is valued at the average of that sell and the current price
  it('values an open trade with its half sold, also when carried', async () => {
    const { parsePaperLines: parse, paperOpenPx, paperOpenPct: openPct, paperAsOf } = await import('../src/shared/paper');
    const rows = [
      { event: 'ENTRY', ts: '2026-12-14T09:30:05', code: '010060', name: 'x', entry: 10310, tp_px: 10516.2, sl_px: 10134.7, trail: { sl_pct: 1.7 } },
      { event: 'TRAIL_START', ts: '2026-12-14T09:40:05', code: '010060', price: 10600 },
      { event: 'TRAIL_PEAK', ts: '2026-12-14T09:40:20', code: '010060', stage: 1, peak: 10800 },
      { event: 'PARTIAL', ts: '2026-12-14T09:40:50', code: '010060', px: 10680, frac: 0.5, net_pct: 3.3 },
    ];
    const [t] = parse(rows.map((r) => JSON.stringify(r)).join('\n'));
    expect(t.exitTs).toBeUndefined();
    expect(t.trailing).toBe(true);
    expect(t.partial?.px).toBe(10680);
    expect(paperOpenPx(t, 10500)).toBe(10590);
    expect(paperOpenPx(t, 0)).toBe(0);
    expect(openPct(t, 10500)).toBeCloseTo((10590 / 10310 - 1) * 100);
    // before the half was sold the replay values the whole position at the price
    const before = paperAsOf([t], Date.UTC(2026, 11, 14, 0, 40, 30));
    expect(before[0].partial).toBeUndefined();
    expect(paperOpenPx(before[0], 10500)).toBe(10500);
    // a carried position brings its half along
    const carry = { ...rows[0], event: 'CARRY', carried_from: '20261211', partial: { px: 10680, ts: '2026-12-11T09:40:50', frac: 0.5 } };
    const [c] = parse(JSON.stringify(carry));
    expect(c.partial?.px).toBe(10680);
    expect(c.carriedFrom).toBe('20261211');
    // a closed trade is valued by its EXIT, never re-blended
    expect(paperOpenPx({ partial: { px: 10680, frac: 0.5 }, exitTs: 1 }, 10500)).toBe(10500);
    // replay before the EXIT: open again, the half kept only if sold by then
    const closed = parse([...rows, { event: 'EXIT', ts: '2026-12-14T09:41:20', code: '010060', reason: 'trail', entry: 10310, exit: 10630, net_pct: 2.85, partial: { px: 10680, ts: '2026-12-14T09:40:50', frac: 0.5 } }].map((r) => JSON.stringify(r)).join('\n'));
    expect(paperAsOf(closed, Date.UTC(2026, 11, 14, 0, 41, 0))[0].partial?.px).toBe(10680);
    expect(paperAsOf(closed, Date.UTC(2026, 11, 14, 0, 40, 30))[0].partial).toBeUndefined();
  });

  it('status trail is the rule or null', async () => {
    const { parsePaperStatus: ps } = await import('../src/shared/paper');
    const rule = { sl_pct: 1.7, start_pct: 2, trail_pct: 1, frac: 0.5, step2_pct: 0.8 };
    expect(ps(JSON.stringify({ asof: '2026-12-14T09:00:00', date: '20261214', trail: rule, symbols: [], groups: {} }))?.trail).toEqual(rule);
    expect(ps(JSON.stringify({ asof: '2026-12-14T09:00:00', date: '20261214', symbols: [], groups: {} }))?.trail).toBeNull();
  });
});

// [2026-12-12] (user) Edge AI paper fixed tp / sl (server EDGE_PAPER_EXIT_*): shown when the status label differs from the model label
describe('paper fixed exits', () => {
  it('names the fixed tp / sl only when they differ from the model label and no trailing is on', async () => {
    const { paperFixedExitText } = await import('../src/shared/paper');
    const model = { tp: 5, sl: 2.5, horizon: 60 };
    expect(paperFixedExitText({ label: { tp: 6, sl: 3.5, horizon: 60 }, modelLabel: model })).toBe('익절 +6% · 손절 -3.5% (직접 설정)');
    expect(paperFixedExitText({ label: model, modelLabel: model })).toBeNull();
    expect(paperFixedExitText({ label: { tp: 6, sl: 3.5, horizon: 60 }, modelLabel: model, trail: { sl_pct: 1.7, start_pct: 2, trail_pct: 1, frac: 0.5, step2_pct: 0.8 } })).toBeNull();
    expect(paperFixedExitText({ label: { tp: 6, sl: 3.5 } })).toBeNull();
    expect(paperFixedExitText(null)).toBeNull();
  });
});

// [2026-12-16] Adaptive exit engine (8 inputs x 3), live/paper order limits (rule/edge/vwap), per-strategy sell & summaries
describe('per-strategy adaptive exit, order limits & sell settings', () => {
  const v = (effective: unknown, running: unknown = effective) => ({ effective, running, pending: effective !== running });

  it('parses and validates adaptive exit 8-parameter configs across rule, edge, and vwap', async () => {
    const p = await import('../src/shared/paper');
    const data = {
      values: {
        RULE_ADAPTIVE_TP_NORMAL_1_PCT: v(2),
        RULE_ADAPTIVE_TP_NORMAL_2_PCT: v(3),
        RULE_ADAPTIVE_TP_NORMAL_3_PCT: v(4),
        RULE_ADAPTIVE_TP_SURGE_1_PCT: v(3),
        RULE_ADAPTIVE_TP_SURGE_2_PCT: v(4),
        RULE_ADAPTIVE_TP_SURGE_3_PCT: v(5),
        RULE_ADAPTIVE_SL_MIN_PCT: v(1.2),
        RULE_ADAPTIVE_SL_MAX_PCT: v(2.0),
      },
    };
    const parsed = p.parseAdaptiveExit(data, 'rule')!;
    expect(parsed).not.toBeNull();
    expect([parsed.tpNormal1.effective, parsed.tpSurge3.effective, parsed.slMin.effective, parsed.slMax.effective]).toEqual([2, 5, 1.2, 2]);
    expect(p.parseAdaptiveExit(data, 'edge')).toBeNull();
    expect(p.adaptiveExitInput('2.5')).toBe(2.5);
    expect(p.adaptiveExitInput('0')).toBeNull();
    expect(p.adaptiveExitInput('31')).toBeNull();
    expect(p.adaptiveExitError(p.ADAPTIVE_EXIT_DEFAULTS)).toBeNull();
    expect(p.adaptiveExitError({ ...p.ADAPTIVE_EXIT_DEFAULTS, tpNormal2: 1.5 })).toMatch(/일반/);
    expect(p.adaptiveExitError({ ...p.ADAPTIVE_EXIT_DEFAULTS, tpSurge3: 3.5 })).toMatch(/급등/);
    expect(p.adaptiveExitError({ ...p.ADAPTIVE_EXIT_DEFAULTS, slMin: 2.5 })).toMatch(/손절/);
    expect(p.adaptiveExitChanges('vwap', p.ADAPTIVE_EXIT_DEFAULTS).VWAP_ADAPTIVE_TP_NORMAL_1_PCT).toBe(2);
  });

  it('parses per-strategy live/paper limits, sell settings, edge extra exit, and summaries', async () => {
    const p = await import('../src/shared/paper');
    const data = {
      values: {
        MAX_ORDER_AMOUNT_KRW: v(1000000),
        MAX_OPEN_POSITIONS: v(6),
        RULE_LIVE_MAX_ENTRIES_PER_DAY: v(20),
        DAILY_LOSS_LIMIT_KRW: v(150000),
        RULE_PAPER_ORDER_KRW: v(500000),
        RULE_PAPER_MAX_POSITIONS: v(6),
        RULE_PAPER_MAX_ENTRIES_PER_DAY: v(20),
        RULE_PAPER_DAILY_LOSS_KRW: v(150000),
        EDGE_AUTO_SELL_MODE: v('stop_only', 'all'),
        EDGE_AUTO_SELL_SCOPE: v('all'),
        EDGE_DAY_CLOSE_ENABLED: v(false, true),
        EDGE_EXIT_TP_PCT: v(0),
        EDGE_EXIT_SL_PCT: v(2.5),
        EDGE_EXIT_HORIZON_MIN: v(0),
      },
    };
    const ruleLim = p.parseStrategyLimits(data, 'rule');
    expect(ruleLim.live?.entries.effective).toBe(20);
    expect(ruleLim.paper?.order.effective).toBe(500000);
    expect(p.strategyLimitInput('rule', false, 'order', '500,000')).toBe(500000);
    expect(p.strategyLimitInput('edge', true, 'order', '2,000,000')).toBeNull();
    expect(p.strategyLimitInput('edge', false, 'order', '2,000,000')).toBe(2000000);
    expect(p.strategyLimitChanges('edge', false, { order: 600000, positions: 3, entries: 15, loss: 100000 })).toEqual({
      EDGE_PAPER_ORDER_KRW: 600000,
      EDGE_ONLY_MAX_POSITIONS: 3,
      EDGE_ONLY_MAX_ENTRIES_PER_DAY: 15,
      EDGE_PAPER_DAILY_LOSS_KRW: 100000,
    });
    const edgeSell = p.parseStrategySell(data, 'edge');
    expect(edgeSell.mode).toEqual({ effective: 'stop_only', running: 'all', pending: true });
    expect(edgeSell.scope?.effective).toBe('all');
    expect(edgeSell.dayClose).toEqual({ effective: 'false', running: 'true', pending: true });
    expect(p.parseEdgeExit(data)?.sl.effective).toBe(2.5);
    expect(p.edgeExitChanges({ tp: 0, sl: 2.5, horizon: 0 })).toEqual({ EDGE_EXIT_TP_PCT: 0, EDGE_EXIT_SL_PCT: 2.5, EDGE_EXIT_HORIZON_MIN: 0 });
    const status = {
      rule_live: { held: [{ code: '005930', qty: 3, avg_price: 70000 }], open_buys: [], today: { entries: 2, realized: 15000 } },
      vwap_paper: { held: [], open_buys: ['000660'], today: { entries: 1, realized: -3000 } },
    };
    expect(p.parseRuleLiveSummary(status)?.entries).toBe(2);
    expect(p.parsePaperSummary(status, 'vwap')?.realized).toBe(-3000);
  });
});

import { limitRangeFor } from '../src/shared/paper';
describe('limitRangeFor live entries (2026-12-18)', () => {
  it('VWAP live 하루 횟수 goes up to 50, Edge AI live stays at 20', () => {
    expect(limitRangeFor('vwap', true, 'entries')).toEqual([1, 50]);
    expect(limitRangeFor('edge', true, 'entries')).toEqual([1, 20]);
    expect(limitRangeFor('vwap', true, 'positions')).toEqual([1, 20]);
    expect(limitRangeFor('edge', true, 'positions')).toEqual([1, 5]);
  });
});

// [2026-12-25] AutoBotH tests the AutoBotHtsH copy does not have (kept when the method screens were synced)
describe('Edge AI model meta (current_meta.json)', () => {
  it('summarises the new-label model', async () => {
    const { parseEdgeMeta, edgeLabelKo } = await import('../src/shared/paper');
    const meta = {
      model_id: '20261112_165714', created: '2026-11-12T16:57:14', threshold: 0.3388, promoted: false, dataset: 'v2_tp2_sl1.77_h400_0e91bb',
      n_days: 89, train_range: '20260814~20261111', label: { tp: 2, sl: 1.77, horizon: 400, slip_ticks: 1, target: 'y_tp' },
      promotion: { auc_oos: 0.718, base: { n: 244054, mean_net: -0.5636 }, kept: { n: 47583, mean_net: -0.586 },
        run_base: { n: 244054, tp2: 0.196, tp3: 0.112, tp5: 0.042, stopped: 0.326 }, run_kept: { n: 47583, tp2: 0.355, tp3: 0.241, tp5: 0.111, stopped: 0.592 } },
    };
    const m = parseEdgeMeta(JSON.stringify(meta))!;
    expect([m.modelId, m.threshold, m.promoted, m.target, m.nDays, m.aucOos]).toEqual(['20261112_165714', 0.3388, false, 'y_tp', 89, 0.718]);
    expect(m.kept).toEqual({ n: 47583, meanNet: -0.586 });
    expect(m.runKept).toEqual({ tp2: 0.355, tp3: 0.241, tp5: 0.111, stopped: 0.592 });
    expect(edgeLabelKo(m)).toBe('손절(-1.77%) 전에 +2% 도달');
  });

  it('reads an older meta without target / run-up stats and rejects other text', async () => {
    const { parseEdgeMeta, edgeLabelKo } = await import('../src/shared/paper');
    const m = parseEdgeMeta(JSON.stringify({ model_id: '20261111_222939', threshold: 0.52, promoted: true, label: { tp: 2, sl: 1.7, horizon: 60 }, promotion: {} }))!;
    expect([m.target, m.promoted, m.runKept, m.kept, m.aucOos]).toEqual(['y', true, null, null, null]);
    expect(edgeLabelKo(m)).toBe('+2% / -1.7% / 60분 순손익 > 0');
    expect([m.noTrade, m.role]).toEqual([false, 'gate']);
    // [2026-11-27] the trade model: no cut with a positive expectancy = threshold 1 + no_trade
    const { edgeCutText } = await import('../src/shared/paper');
    const n = parseEdgeMeta(JSON.stringify({ model_id: 'x', threshold: 1.0, no_trade: true, role: 'trade', promoted: false, label: { tp: 3, sl: 1.27, horizon: 300, target: 'y' } }))!;
    expect([n.noTrade, n.role, n.threshold]).toEqual([true, 'trade', 1]);
    expect(edgeCutText(n.threshold, n.noTrade)).toBe('없음 (매수 안 함)');
    expect([edgeCutText(1), edgeCutText(0.3312), edgeCutText(undefined), edgeCutText(null)]).toEqual(['없음 (매수 안 함)', '0.331', '-', '-']);
    expect(parseEdgeMeta('{broken')).toBeNull();
    expect(parseEdgeMeta('{"threshold":0.5}')).toBeNull();
  });
});

// [2026-11-27] rule trade variant, VWAP trade keys and the paper books
describe('rule variant / VWAP trade / paper books', () => {
  it('parses the variant and the VWAP keys from an r016 get answer', async () => {
    const p = await import('../src/shared/paper');
    const v = (effective: unknown, running: unknown = effective) => ({ effective, running, pending: effective !== running });
    const data = { values: { RULE_TRADE_VARIANT: v('extended', 'normal'), VWAP_TRADE_MODE: v('paper'), VWAP_TRADE_TP_PCT: v(3.0), VWAP_TRADE_SL_PCT: v(1.27), VWAP_TRADE_HORIZON_MIN: v(300) } };
    expect(p.parseRuleVariant(data)).toEqual({ effective: 'extended', running: 'normal', pending: true });
    expect(p.ruleVariantOf('extended')).toBe('extended');
    expect(p.ruleVariantOf('weird')).toBe('normal');
    expect(p.parseVwapMode(data)!.effective).toBe('paper');
    const ex = p.parseVwapExit(data)!;
    expect([ex.tp.effective, ex.sl.effective, ex.horizon.effective]).toEqual([3, 1.27, 300]);
    expect(p.vwapExitChanges({ tp: 2.5, sl: 1, horizon: 120.4 })).toEqual({ VWAP_TRADE_TP_PCT: 2.5, VWAP_TRADE_SL_PCT: 1, VWAP_TRADE_HORIZON_MIN: 120 });
    // an older server without the keys
    expect([p.parseRuleVariant({ values: {} }), p.parseVwapMode({ values: {} }), p.parseVwapExit({ values: {} })]).toEqual([null, null, null]);
  });

  it('maps the paper books to their file prefixes and knows the VWAP stages', async () => {
    const p = await import('../src/shared/paper');
    expect([p.paperBookOf('vwap'), p.paperBookOf(undefined), p.paperBookOf('x')]).toEqual(['vwap', 'edge', 'edge']);
    expect(p.PAPER_BOOK_PREFIX).toEqual({ edge: 'edge_only', vwap: 'vwap_paper' });
    for (const s of ['below_vwap', 'no_trend', 'no_tick_cross', 'chase', 'price_drop', 'stale']) expect(p.PAPER_STAGE_KO[s]).toBeTruthy();
    // a VWAP ENTRY has no probability
    const t = p.parsePaperLines('{"event":"ENTRY","ts":"2026-11-27T09:30:30","code":"005930","name":"삼성전자","entry":103.2,"prob":null,"threshold":null,"trigger":"VWAP_gap=+1.50%_MA5_UP_TICK60_MA5_MA15@09:30:20","tp_px":106.3,"sl_px":101.9,"horizon":300,"group":"watch"}');
    expect([t.length, t[0].prob, t[0].tpPx]).toEqual([1, undefined, 106.3]);
  });
});

// [2026-11-27] VWAP trade live orders
describe('VWAP live keys', () => {
  it('parses the switch, the limits and the day summary', async () => {
    const p = await import('../src/shared/paper');
    const v = (effective: unknown, running: unknown = effective) => ({ effective, running, pending: effective !== running });
    const data = { values: { VWAP_TRADE_LIVE_ORDERS: v(true, false), VWAP_LIVE_ORDER_KRW: v(100000), VWAP_LIVE_MAX_POSITIONS: v(1), VWAP_LIVE_MAX_ENTRIES_PER_DAY: v(2), VWAP_LIVE_DAILY_LOSS_KRW: v(10000) } };
    expect(p.parseVwapLive(data)).toEqual({ effective: 'true', running: 'false', pending: true });
    const lim = p.parseVwapLiveLimits(data)!;
    expect([lim.order.effective, lim.positions.effective, lim.entries.effective, lim.loss.effective]).toEqual([100000, 1, 2, 10000]);
    expect(p.parseEdgeLiveLimits(data)).toBeNull(); // the edge keys are not in this answer
    expect(p.vwapLiveLimitChanges({ order: 150000, positions: 2, entries: 3, loss: 20000 })).toEqual({
      VWAP_LIVE_ORDER_KRW: 150000, VWAP_LIVE_MAX_POSITIONS: 2, VWAP_LIVE_MAX_ENTRIES_PER_DAY: 3, VWAP_LIVE_DAILY_LOSS_KRW: 20000,
    });
    const status = { edge_live: { held: [], open_buys: [], today: { entries: 0 } }, vwap_live: { held: [{ code: '005930', qty: 9, avg_price: 10050 }], open_buys: [], today: { entries: 1, realized: -1200 } } };
    const s = p.parseVwapLiveSummary(status)!;
    expect([s.held[0].code, s.held[0].qty, s.entries, s.realized]).toEqual(['005930', 9, 1, -1200]);
    expect(p.parseEdgeLiveSummary(status)!.held).toEqual([]);
    expect([p.parseVwapLive({ values: {} }), p.parseVwapLiveLimits({ values: {} }), p.parseVwapLiveSummary({})]).toEqual([null, null, null]);
  });
});

// [2026-11-27] settings windows of the Edge AI trade / the VWAP trade
describe('strategy settings sections', () => {
  it('lists each key once, never the on / off switches of the cards', async () => {
    const p = await import('../src/shared/paper');
    for (const kind of ['edge', 'vwap'] as const) {
      const keys = p.strategyKeys(kind);
      expect(new Set(keys).size).toBe(keys.length);
      expect(keys.length).toBeGreaterThan(10);
      for (const k of ['EDGE_LIVE_ORDERS', 'EDGE_ONLY_MODE', 'EDGE_ONLY_LOG_ONLY', 'VWAP_TRADE_MODE', 'VWAP_TRADE_LIVE_ORDERS']) expect(keys).not.toContain(k);
      expect(keys.every((k) => k.startsWith(kind === 'edge' ? 'EDGE_' : 'VWAP_') || (kind === 'vwap' && /^(LIVE_|LAST_STOP_LOSS_PCT$)/.test(k)))).toBe(true);
    }
  });

  it('shows the percent keys of these trades as percent, not as ratios', async () => {
    const { pctHint } = await import('../src/shared/control');
    expect(pctHint('VWAP_TRADE_TP_PCT', 3)).toBe('= 3%');
    expect(pctHint('VWAP_TRADE_CHASE_MAX_PCT', 0.5)).toBe('= 0.5%');
    expect(pctHint('EDGE_ONLY_SL_PCT', 1.27)).toBe('= 1.27%');
    expect(pctHint('RULE_EXIT_TP_PCT', 2)).toBe('= 2%');
    expect(pctHint('EDGE_TP_PCT', 0.02)).toBe('= 2.00%'); // a ratio key stays a ratio
  });
});

describe('[2026-12-07] carried paper positions (당일 청산 off, server r022 CARRY / CARRIED)', () => {
  const entry = { code: '005930', name: '삼성전자', ts: '2026-12-07T10:00:00', entry: 100, tp_px: 105, sl_px: 97.7, horizon: 300 };
  it('the earlier day drops the carried trade; the later day lists it once with the first buy', () => {
    const day1 = [JSON.stringify({ event: 'ENTRY', ...entry }), JSON.stringify({ event: 'CARRIED', ts: '2026-12-08T07:58:00', code: '005930', to: '20261208' })].join('\n');
    expect(parsePaperLines(day1)).toEqual([]);
    const day2 = [
      JSON.stringify({ event: 'CARRY', ...entry, carried_from: '20261207', carried_at: '2026-12-08T07:58:00' }),
      JSON.stringify({ event: 'EXIT', ts: '2026-12-08T09:05:00', code: '005930', reason: 'tp', exit: 105, net_pct: 4.7, held_min: 1385 }),
    ].join('\n');
    const t = parsePaperLines(day2);
    expect(t).toHaveLength(1);
    expect(t[0]).toMatchObject({ code: '005930', entry: 100, carriedFrom: '20261207', reason: 'tp', netPct: 4.7 });
    expect(new Date(t[0].entryTs).toISOString()).toBe('2026-12-07T01:00:00.000Z');
  });
});

describe('probBuckets', () => {
  const t = (prob: number | undefined, netPct: number) => ({ code: 'x', prob, netPct }) as never;
  it('groups by 0.02 bands, lowest first, skips trades without a probability', () => {
    const b = probBuckets([t(0.305, 1), t(0.319, -1), t(0.32, 2), t(0.341, -0.5), t(undefined, 3)]);
    expect(b.map((x) => [x.lo, x.hi, x.n, x.wins])).toEqual([
      [0.3, 0.32, 2, 1],
      [0.32, 0.34, 1, 1],
      [0.34, 0.36, 1, 0],
    ]);
    expect(b[0].winRate).toBe(50);
    expect(b[0].meanPct).toBe(0);
  });
});

// [2026-12-08] (user) 가상 보유: bands by the evaluation at the current price (pctOf)
describe('probBuckets pctOf', () => {
  it('counts with the given rate and skips trades it has none for', () => {
    const rows = [{ code: 'a', prob: 0.31 }, { code: 'b', prob: 0.315 }, { code: 'c', prob: 0.33 }] as never[];
    const ev: Record<string, number | undefined> = { a: 2, b: -1, c: undefined };
    const b = probBuckets(rows, 0.02, (t) => ev[(t as { code: string }).code]);
    expect(b.map((x) => [x.lo, x.n, x.wins, x.meanPct])).toEqual([[0.3, 2, 1, 0.5]]);
  });
});

describe('edgeProbAt', () => {
  const rows = [{ ts: 1000, prob: 0.3 }, { ts: 61_000, prob: 0.32 }, { ts: 121_000, prob: 0.35 }];
  it('takes the last row at or before the time, within the gap', () => {
    expect(edgeProbAt(rows, 61_000)).toBe(0.32);
    expect(edgeProbAt(rows, 100_000)).toBe(0.32);
    expect(edgeProbAt(rows, 500)).toBeUndefined();
    expect(edgeProbAt(rows, 121_000 + 11 * 60_000)).toBeUndefined();
    expect(edgeProbAt([], 5)).toBeUndefined();
  });
});

// [2026-12-16] Adaptive exit engine (8 inputs x 3), live/paper order limits (rule/edge/vwap), per-strategy sell & summaries
describe('per-strategy adaptive exit, order limits & sell settings', () => {
  const v = (effective: unknown, running: unknown = effective) => ({ effective, running, pending: effective !== running });

  it('parses and validates adaptive exit 8-parameter configs across rule, edge, and vwap', async () => {
    const p = await import('../src/shared/paper');
    const data = {
      values: {
        RULE_ADAPTIVE_TP_NORMAL_1_PCT: v(2),
        RULE_ADAPTIVE_TP_NORMAL_2_PCT: v(3),
        RULE_ADAPTIVE_TP_NORMAL_3_PCT: v(4),
        RULE_ADAPTIVE_TP_SURGE_1_PCT: v(3),
        RULE_ADAPTIVE_TP_SURGE_2_PCT: v(4),
        RULE_ADAPTIVE_TP_SURGE_3_PCT: v(5),
        RULE_ADAPTIVE_SL_MIN_PCT: v(1.2),
        RULE_ADAPTIVE_SL_MAX_PCT: v(2.0),
      },
    };
    const parsed = p.parseAdaptiveExit(data, 'rule')!;
    expect(parsed).not.toBeNull();
    expect([parsed.tpNormal1.effective, parsed.tpSurge3.effective, parsed.slMin.effective, parsed.slMax.effective]).toEqual([2, 5, 1.2, 2]);
    expect(p.parseAdaptiveExit(data, 'edge')).toBeNull();
    expect(p.adaptiveExitInput('2.5')).toBe(2.5);
    expect(p.adaptiveExitInput('0')).toBeNull();
    expect(p.adaptiveExitInput('31')).toBeNull();
    expect(p.adaptiveExitError(p.ADAPTIVE_EXIT_DEFAULTS)).toBeNull();
    expect(p.adaptiveExitError({ ...p.ADAPTIVE_EXIT_DEFAULTS, tpNormal2: 1.5 })).toMatch(/일반/);
    expect(p.adaptiveExitError({ ...p.ADAPTIVE_EXIT_DEFAULTS, tpSurge3: 3.5 })).toMatch(/급등/);
    expect(p.adaptiveExitError({ ...p.ADAPTIVE_EXIT_DEFAULTS, slMin: 2.5 })).toMatch(/손절/);
    expect(p.adaptiveExitChanges('vwap', p.ADAPTIVE_EXIT_DEFAULTS).VWAP_ADAPTIVE_TP_NORMAL_1_PCT).toBe(2);
  });

  it('parses per-strategy live/paper limits, sell settings, edge extra exit, and summaries', async () => {
    const p = await import('../src/shared/paper');
    const data = {
      values: {
        MAX_ORDER_AMOUNT_KRW: v(1000000),
        MAX_OPEN_POSITIONS: v(6),
        RULE_LIVE_MAX_ENTRIES_PER_DAY: v(20),
        DAILY_LOSS_LIMIT_KRW: v(150000),
        RULE_PAPER_ORDER_KRW: v(500000),
        RULE_PAPER_MAX_POSITIONS: v(6),
        RULE_PAPER_MAX_ENTRIES_PER_DAY: v(20),
        RULE_PAPER_DAILY_LOSS_KRW: v(150000),
        EDGE_AUTO_SELL_MODE: v('stop_only', 'all'),
        EDGE_AUTO_SELL_SCOPE: v('all'),
        EDGE_DAY_CLOSE_ENABLED: v(false, true),
        EDGE_EXIT_TP_PCT: v(0),
        EDGE_EXIT_SL_PCT: v(2.5),
        EDGE_EXIT_HORIZON_MIN: v(0),
      },
    };
    const ruleLim = p.parseStrategyLimits(data, 'rule');
    expect(ruleLim.live?.entries.effective).toBe(20);
    expect(ruleLim.paper?.order.effective).toBe(500000);
    expect(p.strategyLimitInput('rule', false, 'order', '500,000')).toBe(500000);
    expect(p.strategyLimitInput('edge', true, 'order', '2,000,000')).toBeNull(); // edge live cap is 1M
    expect(p.strategyLimitInput('edge', false, 'order', '2,000,000')).toBe(2000000); // edge paper cap is 5M
    expect(p.strategyLimitChanges('edge', false, { order: 600000, positions: 3, entries: 15, loss: 100000 })).toEqual({
      EDGE_PAPER_ORDER_KRW: 600000,
      EDGE_ONLY_MAX_POSITIONS: 3,
      EDGE_ONLY_MAX_ENTRIES_PER_DAY: 15,
      EDGE_PAPER_DAILY_LOSS_KRW: 100000,
    });
    const edgeSell = p.parseStrategySell(data, 'edge');
    expect(edgeSell.mode).toEqual({ effective: 'stop_only', running: 'all', pending: true });
    expect(edgeSell.scope?.effective).toBe('all');
    expect(edgeSell.dayClose).toEqual({ effective: 'false', running: 'true', pending: true });
    expect(p.parseEdgeExit(data)?.sl.effective).toBe(2.5);
    expect(p.edgeExitChanges({ tp: 0, sl: 2.5, horizon: 0 })).toEqual({ EDGE_EXIT_TP_PCT: 0, EDGE_EXIT_SL_PCT: 2.5, EDGE_EXIT_HORIZON_MIN: 0 });
    const status = {
      rule_live: { held: [{ code: '005930', qty: 3, avg_price: 70000 }], open_buys: [], today: { entries: 2, realized: 15000 } },
      vwap_paper: { held: [], open_buys: ['000660'], today: { entries: 1, realized: -3000 } },
    };
    expect(p.parseRuleLiveSummary(status)?.entries).toBe(2);
    expect(p.parsePaperSummary(status, 'vwap')?.realized).toBe(-3000);
  });
});

describe('limitRangeFor VWAP live (2026-12-18)', () => {
  it('VWAP live 하루 횟수 up to 50 and 동시 보유 up to 20, Edge AI live unchanged', () => {
    expect(limitRangeFor('vwap', true, 'entries')).toEqual([1, 50]);
    expect(limitRangeFor('vwap', true, 'positions')).toEqual([1, 20]);
    expect(limitRangeFor('edge', true, 'positions')).toEqual([1, 5]);
    expect(limitRangeFor('edge', true, 'entries')).toEqual([1, 20]);
  });
});
