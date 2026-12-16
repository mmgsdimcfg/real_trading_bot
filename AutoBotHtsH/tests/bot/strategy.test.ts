/*
 * Update log
 * - [2026-11-27] type=test - shared/strategy: the method of a real trade (buy block / sell reason), the per-method day summary and
 *   the mode of each method from the control state
 */
import { describe, expect, it } from 'vitest';
import type { Trade } from '../../src/bot/shared/types';
import { paperAsOf } from '../../src/bot/shared/paper';
import { DayEngine } from '../../src/bot/shared/engine';
import { buyStrategyOf, sellStrategyOf, sideExitKo, strategyModeKo, strategyModes, strategySummary } from '../../src/bot/shared/strategy';

const mode = (effective: string, running: string | null = effective) => ({ effective, running, pending: effective !== running && running !== null });

describe('trade method of a real trade', () => {
  it('reads the buy block and the sell reason', () => {
    expect(buyStrategyOf('VWAP_LIVE VWAP_SIGNAL_gap=+0.42%_tick=60')).toBe('vwap');
    expect(buyStrategyOf('EDGE_LIVE EDGE_AI_SIGNAL_p=0.612_thr=0.550_X_bar=10:01')).toBe('edge');
    expect(buyStrategyOf('reason=EDGE_AI_SIGNAL_p=0.6 signal=None')).toBe('edge');
    expect(buyStrategyOf('reason=TRIPLE_CROSS_1MIN_MA5_ABOVE_MA20 signal=None live=1 bb_mid=1.0')).toBe('rule');
    expect(buyStrategyOf('')).toBe('rule');
    expect(sellStrategyOf('VWAP_TP_3.00')).toBe('vwap');
    expect(sellStrategyOf('VWAP_CLOSE_1520')).toBe('vwap');
    expect(sellStrategyOf('EDGE_SL_1.27')).toBe('edge');
    expect(sellStrategyOf('HARD_STOP_LOSS')).toBeNull();
    expect(sideExitKo('VWAP_TIME_300')).toBe('보유 시간');
    expect(sideExitKo('HARD_STOP_LOSS')).toBe('');
  });

  it('the engine tags each trade; a sell without a method reason takes the method of the last buy of the symbol', () => {
    const e = new DayEngine('20261127', { buy: [], sell: [] } as never);
    const blk = (t: string, code: string, side: string, tail: string, d: string[]) => [`2026-11-27 ${t} [INFO] >>> ${code}_X ${side} - ${tail}`, ...d.map((x) => `2026-11-27 ${t} [INFO] *** ${x}`)];
    e.feedBuySellLines([
      ...blk('09:10:00', '111111', 'Buy', 'reason=TRIPLE_CROSS_1MIN_MA5_ABOVE_MA20 signal=None', ['매수시각=2026-11-27 09:10:00 | 매수가격=1,000 | 매수수량=10']),
      ...blk('09:20:00', '222222', 'Buy', 'VWAP_LIVE VWAP_SIGNAL_gap=+0.40%', ['매수시각=2026-11-27 09:20:00 | 매수가격=2,000 | 매수수량=5']),
      ...blk('09:30:00', '222222', 'Sell', '수익금액=300원 | 수익율=3.00% | reason=VWAP_TP_3.00 exch=KRX', ['매수시각=2026-11-27 09:20:00 | 매수가격=2,000 | 매수수량=5', '매도시각=2026-11-27 09:30:00 | 매도가격=2,060 | 매도수량=5']),
      ...blk('09:40:00', '333333', 'Buy', 'EDGE_LIVE EDGE_AI_SIGNAL_p=0.61', ['매수시각=2026-11-27 09:40:00 | 매수가격=3,000 | 매수수량=3']),
      ...blk('09:50:00', '333333', 'Sell', '수익금액=-90원 | 수익율=-1.00% | reason=MANUAL_SELL exch=KRX', ['매수시각=2026-11-27 09:40:00 | 매수가격=3,000 | 매수수량=3', '매도시각=2026-11-27 09:50:00 | 매도가격=2,970 | 매도수량=3']),
      ...blk('10:00:00', '111111', 'Sell', '수익금액=-100원 | 수익율=-1.00% | reason=HARD_STOP_LOSS exch=KRX', ['매수시각=2026-11-27 09:10:00 | 매수가격=1,000 | 매수수량=10', '매도시각=2026-11-27 10:00:00 | 매도가격=990 | 매도수량=10']),
    ]);
    const t = e.getTrades();
    expect(t.map((x) => x.strategy)).toEqual(['rule', 'vwap', 'vwap', 'edge', 'edge', 'rule']);
    expect(t.map((x) => x.ruleVariant)).toEqual([undefined, undefined, undefined, undefined, undefined, undefined]);
    const s = strategySummary(t);
    expect(s.vwap).toEqual({ buys: 1, sells: 1, wins: 1, pnlKrw: 300, unknown: 0, turnover: 20300, unknownAmount: 0 });
    expect(s.edge).toEqual({ buys: 1, sells: 1, wins: 0, pnlKrw: -90, unknown: 0, turnover: 17910, unknownAmount: 0 });
    expect(s.rule).toEqual({ buys: 1, sells: 1, wins: 0, pnlKrw: -100, unknown: 0, turnover: 19900, unknownAmount: 0 });
  });
});

describe('mode of each method', () => {
  it('defaults: rule real, Edge AI paper, VWAP off', () => {
    const m = strategyModes({ strategy: mode('normal'), ruleBuy: mode('true'), paper: mode('paper'), edgeLive: mode('false'), vwapMode: mode('off'), vwapLive: mode('false') });
    expect([m.rule.live, m.edge.live, m.edge.paper, m.vwap.live, m.vwap.paper]).toEqual([true, false, true, false, false]);
    expect([strategyModeKo(m.rule), strategyModeKo(m.edge), strategyModeKo(m.vwap)]).toEqual(['실제 매매', '가상 매매', 'OFF']);
  });
  it('VWAP real orders need the VWAP trade on; with them on the paper book buys nothing new (2026-12-12, user: 가상 or 실전)', () => {
    const on = strategyModes({ strategy: mode('normal'), vwapMode: mode('paper'), vwapLive: mode('true') });
    expect([on.vwap.live, on.vwap.paper]).toEqual([true, false]);
    expect(strategyModeKo(on.vwap)).toBe('실제 매매');
    const rule = strategyModes({ strategy: mode('normal'), ruleBuy: mode('true'), rulePaperMode: mode('paper') });
    expect([rule.rule.live, rule.rule.paper]).toEqual([true, false]);
    const rulePaper = strategyModes({ strategy: mode('normal'), ruleBuy: mode('false'), rulePaperMode: mode('paper') });
    expect([rulePaper.rule.live, rulePaper.rule.paper]).toEqual([false, true]);
    const off = strategyModes({ strategy: mode('normal'), vwapMode: mode('off'), vwapLive: mode('true') });
    expect([off.vwap.live, off.vwap.paper]).toEqual([false, false]);
    const paper = strategyModes({ strategy: mode('normal'), vwapMode: mode('paper'), vwapLive: mode('false') });
    expect([paper.vwap.live, paper.vwap.paper]).toEqual([false, true]);
    // [2026-12-13, Codex review] new VWAP real buys need AUTO_SELL_MODE=all (r003 _vwap_live_config_ok): else paper buys
    const stopOnly = strategyModes({ strategy: mode('normal'), vwapMode: mode('paper'), vwapLive: mode('true'), autoSell: mode('stop_only') });
    expect([stopOnly.vwap.live, stopOnly.vwap.paper]).toEqual([false, true]);
    const all = strategyModes({ strategy: mode('normal'), vwapMode: mode('paper'), vwapLive: mode('true'), autoSell: mode('all') });
    expect([all.vwap.live, all.vwap.paper]).toEqual([true, false]);
    // [2026-12-13, Codex re-review] AUTO_SELL_MODE: its pending restart counts, a running bot that did not report it = unknown
    const asPending = strategyModes({ strategy: mode('normal'), vwapMode: mode('paper'), vwapLive: mode('true'), autoSell: mode('stop_only', 'all') });
    expect([asPending.vwap.live, asPending.vwap.pending]).toEqual([true, true]);
    const asUnknown = strategyModes({ strategy: mode('normal'), vwapMode: mode('paper'), vwapLive: mode('true'), autoSell: mode('all', null) });
    expect(asUnknown.vwap.live).toBeNull();
    expect(asUnknown.vwap.paper).toBeNull();                       // [2026-12-13 re-review] not "paper" either
    expect(strategyModeKo(asUnknown.vwap)).toBe('확인 안 됨');
    const asUnknownRefused = strategyModes({ strategy: mode('normal'), vwapMode: mode('paper'), vwapLive: mode('true'), autoSell: mode('all', null),
      status: { running: true, snapshot: { live_orders: { vwap: false } } } as never });
    expect([asUnknownRefused.vwap.live, asUnknownRefused.vwap.paper]).toEqual([false, true]);   // the bot's own word wins
    // the running r003 said it did not start the real VWAP orders (status.snapshot.live_orders.vwap=false): paper
    const refused = strategyModes({ strategy: mode('normal'), vwapMode: mode('paper'), vwapLive: mode('true'),
      status: { running: true, snapshot: { live_orders: { vwap: false } } } as never });
    expect([refused.vwap.live, refused.vwap.paper]).toEqual([false, true]);
    const stopped = strategyModes({ strategy: mode('normal'), vwapMode: mode('paper'), vwapLive: mode('true'),
      status: { running: false, snapshot: { live_orders: { vwap: false } } } as never });
    expect(stopped.vwap.live).toBe(true);                          // a stopped bot's last snapshot says nothing now
    // [2026-12-13, re-review 2] the bot runs without its own snapshot (an older r003 / the first seconds): nothing claimed
    const noSnap = strategyModes({ strategy: mode('normal', null), vwapMode: mode('paper', null), vwapLive: mode('true', null), ruleBuy: mode('true', null),
      status: { running: true, applied_state_known: false } as never });
    expect([noSnap.vwap.live, noSnap.vwap.paper, noSnap.rule.live, noSnap.edge.paper]).toEqual([null, null, null, null]);
    expect(strategyModeKo(noSnap.vwap)).toBe('확인 안 됨');
    // a snapshot without live_orders (an older r003) of a dry-run run: no real order
    const oldDry = strategyModes({ strategy: mode('normal'), vwapMode: mode('paper'), vwapLive: mode('true'),
      status: { running: true, dry_run: true, snapshot: { pid: 1 } } as never });
    expect([oldDry.vwap.live, oldDry.vwap.paper]).toEqual([false, true]);
    // the bot is stopped and its next start is a dry-run (r003.env): VWAP buys on paper
    const nextDry = strategyModes({ strategy: mode('normal', null), vwapMode: mode('paper', null), vwapLive: mode('true', null),
      status: { running: false, desired: { dry_run: true } } as never });
    expect([nextDry.vwap.live, nextDry.vwap.paper]).toEqual([false, true]);
  });
  it('the running bot wins over the stored setting, and the difference is "pending"', () => {
    const m = strategyModes({ strategy: mode('normal'), vwapMode: mode('paper'), vwapLive: mode('true', 'false') });
    expect([m.vwap.live, m.vwap.paper, m.vwap.pending, m.vwap.fromRunning]).toEqual([false, true, true, true]);
  });
  it('nothing read: nothing is claimed', () => {
    const m = strategyModes({});
    expect([m.rule.live, m.edge.live, m.vwap.live, m.vwap.paper]).toEqual([null, null, null, null]);
    expect(strategyModeKo(m.vwap)).toBe('확인 안 됨');
  });
  it('TRADING_STRATEGY_MODE=edge: Edge AI places the real orders, no rule trade', () => {
    const m = strategyModes({ strategy: mode('edge'), ruleBuy: mode('true'), paper: mode('paper') });
    expect([m.rule.live, m.edge.live, m.edge.paper]).toEqual([false, true, false]);
  });

  it('uses per-strategy sell modes when present and allows VWAP extra bounds=0 under adaptive exit', () => {
    const zero = { tp: { effective: 0, running: 0, pending: false }, sl: { effective: 0, running: 0, pending: false }, horizon: { effective: 0, running: 0, pending: false } };
    const m = strategyModes({
      strategy: mode('normal'),
      autoSell: mode('all'),
      edgeLive: mode('true'),
      paper: mode('paper'),
      vwapMode: mode('paper'),
      vwapLive: mode('true'),
      vwapExit: zero,
      adaptiveExit: { vwap: {} as never },
      strategySell: {
        rule: { mode: mode('all'), scope: mode('bot_only'), dayClose: mode('true') },
        edge: { mode: mode('stop_only'), scope: mode('bot_only'), dayClose: mode('true') },
        vwap: { mode: mode('all'), scope: mode('bot_only'), dayClose: mode('true') },
      },
    });
    expect(m.edge.live).toBe(false);
    expect(m.edge.paper).toBe(true);
    expect(m.vwap.live).toBe(true);
    expect(m.vwap.paper).toBe(false);
  });
});

describe('sells without a known result', () => {
  it('are counted apart: not a 0 in the sum, not in the win rate', () => {
    const t = (p: Partial<Trade>): Trade => ({ code: '000001', name: 'A', side: 'SELL', ts: 1, price: 100, qty: 1, reason: '', raw: '', ...p });
    const s = strategySummary([t({ pnlKrw: 500 }), t({ pnlKrw: undefined }), t({ pnlKrw: -200 })]);
    expect(s.rule).toEqual({ buys: 0, sells: 3, wins: 1, pnlKrw: 300, unknown: 1, turnover: 300, unknownAmount: 0 });
  });
});

describe('the paper book at a replay cursor', () => {
  it('leaves out later buys and keeps a position open that was closed after the cursor', () => {
    const rows = [
      { code: 'A', entryTs: 100, entry: 10, exitTs: 200, exit: 11, netPct: 1 },
      { code: 'B', entryTs: 150, entry: 10, exitTs: 400, exit: 9, netPct: -2, reason: 'sl' },
      { code: 'C', entryTs: 350, entry: 10 },
    ] as never[];
    const at = paperAsOf(rows, 300) as unknown as { code: string; exitTs?: number; netPct?: number }[];
    expect(at.map((t) => t.code)).toEqual(['A', 'B']);
    expect(at[0].exitTs).toBe(200);
    expect(at[1].exitTs).toBeUndefined(); // still open at the cursor
    expect(at[1].netPct).toBeUndefined();
    expect(paperAsOf(rows, null)).toBe(rows);
  });
});


describe('[2026-12-14] rule variant of a real rule trade (user 2026-12-14: "규칙 매매 (미분류)")', () => {
  it('is read from the word r003 appends to the Buy line, and the sell takes it', () => {
    const e = new DayEngine('20261214', { buy: [], sell: [] } as never);
    e.feedBuySellLines([
      // 232680 2026-12-14, as r003 wrote it
      '2026-12-14 09:37:23 [INFO] >>> 232680_라온로보틱스 Buy - reason=TRIPLE_CROSS_1MIN_MA5_ABOVE_MA20+TICK60_GOLDEN_CROSS+HYBRID_3MIN_CTX_SCORE_10 signal=None live=15,510 bb_mid=15567.0 bar_close=15,530 ma5=15428.0 VOL=7,520 VOLMA=7,585 vol_ratio=0.9915 rule_variant=extended',
      '2026-12-14 09:37:23 [INFO] *** 매수시각=2026-12-14 09:34:20 | 매수가격=15,515 | 매수수량=18',
      '2026-12-14 09:54:45 [INFO] >>> 232680_라온로보틱스 Sell - 수익금액=-270원 | 수익율=-0.10% | reason=ADAPTIVE_TIME_STOP_20MIN exch=KRX',
      '2026-12-14 09:54:45 [INFO] *** 매수시각=2026-12-14 09:34:20 | 매수가격=15,515 | 매수수량=18',
      '2026-12-14 09:54:45 [INFO] *** 매도시각=2026-12-14 09:54:45 | 매도가격=15,500 | 매도수량=18',
      '2026-12-14 10:00:00 [INFO] >>> 111111_X Buy - reason=TRIPLE_CROSS_1MIN_MA5_ABOVE_MA20 signal=None rule_variant=normal',
      '2026-12-14 10:00:00 [INFO] *** 매수시각=2026-12-14 10:00:00 | 매수가격=1,000 | 매수수량=1',
      '2026-12-14 10:05:00 [INFO] >>> 222222_X Buy - reason=TRIPLE_CROSS_1MIN_MA5_ABOVE_MA20 note=xrule_variant=extended',
      '2026-12-14 10:05:00 [INFO] *** 매수시각=2026-12-14 10:05:00 | 매수가격=1,000 | 매수수량=1',
    ]);
    const t = e.getTrades();
    expect(t.map((x) => [x.code, x.side, x.strategy, x.ruleVariant])).toEqual([
      ['232680', 'BUY', 'rule', 'extended'],
      ['232680', 'SELL', 'rule', 'extended'],
      ['111111', 'BUY', 'rule', 'normal'],
      ['222222', 'BUY', 'rule', undefined], // not a word of its own
    ]);
  });

  it('(Codex 65) the last word wins, a longer value or a side strategy gets none, the "|" form still works, a sell keeps the buy\'s', () => {
    const e = new DayEngine('20261214', { buy: [], sell: [] } as never);
    const blk = (t: string, code: string, side: string, tail: string) => [`2026-12-14 ${t} [INFO] >>> ${code}_X ${side} - ${tail}`, `2026-12-14 ${t} [INFO] *** 매수시각=2026-12-14 ${t} | 매수가격=1,000 | 매수수량=1`];
    e.feedBuySellLines([
      ...blk('10:00:00', '111111', 'Buy', 'reason=TRIPLE_CROSS signal=None note=rule_variant=normal rule_variant=extended'),
      ...blk('10:01:00', '222222', 'Buy', 'reason=TRIPLE_CROSS signal=None rule_variant=extended_extra'),
      ...blk('10:02:00', '333333', 'Buy', 'reason=TRIPLE_CROSS | rule_variant=normal'),
      ...blk('10:03:00', '444444', 'Buy', 'reason=TRIPLE_CROSS signal=None rule_variant=extended'),
      ...blk('10:04:00', '444444', 'Buy', 'VWAP_LIVE VWAP_SIGNAL_gap=+0.40% rule_variant=extended'),
      ...blk('10:05:00', '333333', 'Sell', '수익금액=0원 | 수익율=0.00% | reason=HARD_STOP_LOSS rule_variant=extended exch=KRX'),
    ]);
    expect(e.getTrades().map((x) => [x.code, x.side, x.strategy, x.ruleVariant])).toEqual([
      ['111111', 'BUY', 'rule', 'extended'],
      ['222222', 'BUY', 'rule', undefined],
      ['333333', 'BUY', 'rule', 'normal'],
      ['444444', 'BUY', 'rule', 'extended'],
      ['444444', 'BUY', 'vwap', undefined],
      ['333333', 'SELL', 'rule', 'normal'],
    ]);
  });
});
