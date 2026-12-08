/*
 * Update log
 * - [2026-12-08] type=test - [BUY FAIL] / [ORDER BLOCK] / [STOP CANCEL] on the ORDER rows (were 알 수 없는 태그)
 * - [2026-12-08] type=test - [BUY RECHECK] (_022 second look) results and reasons
 * - [2026-11-04] type=test - Parser unit tests (guide 7: (a) line grammar, (b) every row of the 3.1/3.2 tables,
 *   (c) buy_sell block parsing, (d) incremental reads in two pieces, (e) incomplete last line held back)
 * - [2026-11-05] type=test - Symbol list: emoji tag [HOLD SKIP], _buy_sell file-name suffix, WATCH name priority, [WARMUP]-only ETFs
 */

import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { LineBuffer } from '../src/shared/lineBuffer';
import { parseMainLine } from '../src/shared/logLine';
import { classify, keyRemap, remapKey } from '../src/shared/mapping';
import { DayEngine } from '../src/shared/engine';
import { reasonKo } from '../src/shared/reasonKo';
import { classifyLogFile } from '../src/shared/files';
import type { ConditionsDoc } from '../src/shared/types';
import { fmtKstDateTime } from '../src/shared/time';

const conditions = JSON.parse(readFileSync(join(__dirname, '../resources/conditions_snapshot.json'), 'utf8')) as ConditionsDoc;

const L = (time: string, tag: string, body: string) => `2026-11-04 ${time},593 [INFO]   [${tag.padEnd(12)}] ${body}`;

describe('(a) main log line grammar', () => {
  it('parses a tagged symbol line', () => {
    const p = parseMainLine(
      '2026-11-04 09:08:12,593 [INFO]   [BUY EVAL    ] 159010_아스플로   | OK TRIPLE_CROSS_1MIN_MA5_ABOVE_MA20+TICK120_GOLDEN_CROSS+HYBRID_3MIN_CTX_SCORE_12 | 09:07:56 | LIVE 29,050 | x',
    );
    expect(p.kind).toBe('tagged');
    if (p.kind !== 'tagged') return;
    expect(p.tag).toBe('BUY EVAL');
    expect(p.code).toBe('159010');
    expect(p.name).toBe('아스플로');
    expect(p.rest.startsWith('OK TRIPLE_CROSS')).toBe(true);
    expect(fmtKstDateTime(p.ts)).toBe('2026-11-04 09:08:12');
  });
  it('parses symbol with alias and no-name forms', () => {
    const a = parseMainLine(L('10:50:37', 'REENTRY LIVE', '017900_광전자    (광전자) | BUY qty=55'));
    expect(a.kind === 'tagged' && a.code).toBe('017900');
    const b = parseMainLine(L('09:00:57', 'TICK CROSS', '028260 | tick120 MA5>MA20 at 09:00:57'));
    expect(b.kind === 'tagged' && b.code).toBe('028260');
    const c = parseMainLine(L('09:00:00', 'BUY SKIP', '035720_카카오게~ | ALREADY_TRADED_TODAY_UNTIL_SELL'));
    expect(c.kind === 'tagged' && c.name).toBe('카카오게');
  });
  it('classifies untagged and continuation lines without throwing', () => {
    expect(parseMainLine('2026-11-04 08:30:00,001 [INFO] R003 START pid=1').kind).toBe('untagged');
    expect(parseMainLine('2026-11-04 08:30:00,001 [INFO] WATCH | 159010 | 아스플로 | NXT=False').kind).toBe('untagged');
    expect(parseMainLine('Traceback (most recent call last):').kind).toBe('continuation');
    expect(parseMainLine('').kind).toBe('blank');
  });
});

describe('(b) log -> condition mapping', () => {
  const buyCases: [string, string, string, string?][] = [
    ['SKIP', 'can_trade_code_now=False', '_001'],
    ['SKIP', 'frame=None', 'PREP'],
    ['SKIP', 'bars=12 < INDICATOR_WARMUP_BARS(30)', 'PREP'],
    ['REJECT', 'SESSION_OPEN_WARMUP | GATES x', '_002'],
    ['BUY SKIP', 'ALREADY_TRADED_TODAY_UNTIL_SELL', '_005'],
    ['BUY SKIP', 'HARD_STOP_REENTRY_BLOCKED_TODAY', '_006'],
    ['BUY SKIP', 'DAILY_LOSS_LIMIT -1.20% <= -1.00%', '_007'],
    ['BUY SKIP', 'MAX_OPEN_POSITIONS 5/5', '_008'],
    ['BUY SKIP', 'CIRCUIT_BREAKER_ACTIVE until=12:24:03 count=3', 'PREP', 'status'],
    ['TRADE', 'BUY REPRICE RESUBMIT | qty=10 | leg=limit', 'ORDER', 'BUY REPRICE RESUBMIT'],
    ['BUY CXL REJ', 'leg=limit | 주문 취소 불가', 'ORDER', 'BUY CXL REJ'],
    ['REJECT', 'TRIPLE_CROSS_MISSING_TICK_ABSTAIN_NO_FILE | GATES', '_009', 'trigger'],
    ['REJECT', 'TICK_LOW_DENSITY_12_LT_30', '_009', 'trigger'],
    ['REJECT', 'TRIPLE_CROSS_1MIN_CHASE_BUY_BB_GAP_2.1%', '_009', 'candle'],
    ['REJECT', 'TRIPLE_CROSS_1MIN_CHASE_BUY_INTRABAR', '_009', 'candle'],
    ['REJECT', 'TRIPLE_CROSS_1MIN_CANDLE_NOT_BULLISH_0.2', '_009', 'candle'],
    ['REJECT', 'TRIPLE_CROSS_1MIN_LIVE_DROP_0.5%', '_009', 'live'],
    ['REJECT', 'TRIPLE_CROSS_1MIN_LIVE_BELOW_BB_MID', '_009', 'live'],
    ['REJECT', 'TRIPLE_CROSS_CHASE_FROM_CROSS_2.10%_GT_1.50%', '_009', 'chase'],
    ['REJECT', 'HYBRID_1MIN_TRIGGER_NONE', '_009', 'legacy'],
    ['REJECT', 'HYBRID_1MIN_FRAME_UNAVAILABLE', '_009', 'legacy'],
    ['REJECT', 'HYBRID_1MIN_FRAME_STALE_last=18:12_expected=18:13 | GATES cross_pass=False', '_009', 'legacy'],
    ['TICK TRIG', 'no tick file before 09:00', '_009', 'trigger'],
    ['REJECT', 'MARKET_REGIME_DOWN_KOSPI', '_010'],
    ['REJECT', 'HYBRID_3MIN_CTX_INSUFFICIENT_BARS', '_011'],
    ['REJECT', 'HYBRID_3MIN_CTX_MISSING_INDICATOR', '_011'],
    ['REJECT', 'HYBRID_3MIN_CTX_LOW_ENTRY_ATR_0.41%_LT_0.60% | GATES a | STEPS 1min_trigger(P) min_entry_atr_volatility(F) min_liquidity_safety(-)', '_012'],
    ['REJECT', 'HYBRID_3MIN_CTX_LOW_VOL_MA_ABS_1000', '_013'],
    ['REJECT', 'HYBRID_3MIN_CTX_LOW_ABS_VOLUME_1000', '_013'],
    ['REJECT', 'HYBRID_3MIN_CTX_LOW_VOLUME_RATIO_0.8', '_013'],
    ['REJECT', 'HYBRID_3MIN_CTX_LOW_TURNOVER_1e8', '_013'],
    ['REJECT', 'EXCESSIVE_RISE_FROM_PREV_CLOSE_25%', '_015'],
    ['REJECT', 'ANTI_CHASE_VWAP_GAP_3.95%_GE_3.00%', '_016'],
    ['REJECT', 'OPENING_GAP_5%', '_017'],
    ['REJECT', 'QUOTE_STATUS_BLOCK_51', '_018'],
    ['REJECT', 'ACCOUNT_SYNC_STALE age=120s', '_019'],
    ['EDGE AI', 'p=0.372 thr=0.310 pass mode=shadow', '_020'],
    ['REJECT', 'EDGE_AI_LOW_PROB_p=0.20_LT_0.31', '_020'],
    ['REJECT', 'SPREAD_NO_QUOTE', '_021'],
    ['REJECT', 'SPREAD_TOO_WIDE 0.8%', '_021'],
    ['SPREAD', 'quote query failed timeout pass', '_021'],
    ['BUY HOLD', 'reason=WAIT_NEXT_POLL_CONFIRM | count=1/2', '_022'],
    ['BUY RECHECK', '_022 1/2 - 이 턴에서 15초 뒤 다시 판정', '_022'],
    ['BUY RECHECK', '_022 두 번째 확인 판정 | 첫 확인 10:20:54 -> 10:21:27', '_022'],
    ['BUY RECHECK', '재확인 안 함 | BAR_CHANGED', '_022'],
    ['BUY RECHECK', '재확인 안 함 | 보유 / 주문 진행 중', '_022'],
    ['REJECT', 'INSUFFICIENT_BUYING_POWER_OR_BUDGET', '_023'],
    ['REJECT', 'STALE_LIVE_PRICE', '_024'],
    ['REJECT', 'ORDERBOOK_ASK_THIN', '_025'],
    ['BUY EVAL', 'OK TRIPLE_CROSS_X+HYBRID_3MIN_CTX_SCORE_12 | 09:07:56 | LIVE 29,050', 'ORDER'],
    ['BUY SUBMIT', 'qty=8 | price=29,050', 'ORDER'],
    ['BUY EXEC', 'qty=8', 'ORDER'],
    ['PENDING', 'side=BUY qty=8 submitted=09:08:12', 'ORDER'],
  ];
  for (const [tag, rest, cond, sub] of buyCases) {
    it(`${tag} ${rest.slice(0, 40)} -> ${cond}${sub ? '/' + sub : ''}`, () => {
      const out = classify(tag, rest);
      expect(out.kind).toBe('event');
      if (out.kind !== 'event') return;
      expect(out.ev.side).toBe('buy');
      expect(out.ev.condKey).toBe(cond);
      if (sub) expect(out.ev.sub).toBe(sub);
    });
  }
  it('[BUY RECHECK] results and reasons', () => {
    const r = (rest: string) => { const o = classify('BUY RECHECK', rest); return o.kind === 'event' ? [o.ev.result, o.ev.reason] : o.kind; };
    expect(r('_022 1/2 - 이 턴에서 15초 뒤 다시 판정')).toEqual(['hold', 'RECHECK_IN_15s']);
    expect(r('_022 두 번째 확인 판정 | 첫 확인 10:20:54 -> 10:21:27')).toEqual(['info', 'RECHECK 10:20:54 -> 10:21:27']);
    expect(r('재확인 안 함 | BAR_CHANGED')).toEqual(['info', 'RECHECK_SKIP BAR_CHANGED']);
  });
  it('[BUY FAIL] / [ORDER BLOCK] / [STOP CANCEL] go to the ORDER rows', () => {
    const r = (tag: string, rest: string) => {
      const o = classify(tag, rest);
      return o.kind === 'event' ? [o.ev.side, o.ev.condKey, o.ev.result, o.ev.reason] : o.kind;
    };
    expect(r('BUY FAIL', 'qty=7 | role=edge | R003HOLD r003 order blocked (stopping / held)'))
      .toEqual(['buy', 'ORDER', 'fail', 'R003HOLD r003 order blocked (stopping / held)']);
    expect(r('ORDER BLOCK', 'buy qty=7 | r003 종료 중')).toEqual(['buy', 'ORDER', 'fail', 'ORDER_BLOCK r003 종료 중']);
    expect(r('ORDER BLOCK', 'sell qty=3 | 이전 r003 의 미확인 주문 보류 중'))
      .toEqual(['sell', 'ORDER', 'fail', 'ORDER_BLOCK 이전 r003 의 미확인 주문 보류 중']);
    expect(r('ORDER BLOCK', 'r003 종료 요청 - 주문하지 않음')).toEqual(['buy', 'ORDER', 'fail', 'ORDER_BLOCK r003 종료 요청 - 주문하지 않음']);
    expect(r('STOP CANCEL', 'side=buy order_no=0012750900 - 종료 전 취소 요청')).toEqual(['buy', 'ORDER', 'info', 'STOP_CANCEL']);
    expect(r('STOP CANCEL', 'side=sell order_no=1 - 종료 전 취소 요청')).toEqual(['sell', 'ORDER', 'info', 'STOP_CANCEL']);
    expect(r('STOP CANCEL', 'order_no=0012746900 cancel rejected (이미 체결/종료 가능): UNKNOWN_ORDER_ERROR'))
      .toEqual(['buy', 'ORDER', 'info', 'STOP_CANCEL_REJECTED']);
    expect(r('STOP CANCEL', 'order_no=1 cancel error: timeout')).toEqual(['buy', 'ORDER', 'fail', 'STOP_CANCEL_ERROR']);
  });
  it('parses STEPS diagnostics', () => {
    const out = classify('REJECT', buyCases.find((c) => c[2] === '_012')![1]);
    expect(out.kind === 'event' && out.ev.steps).toEqual({ '1min_trigger': 'P', min_entry_atr_volatility: 'F', min_liquidity_safety: '-' });
  });

  const sellCases: [string, string, string, string][] = [
    ['SELL HOLD', 'AUX_BLOCKED_SCORE_3_PNL_0.20%_LT_0.50%', '_015', 'hold'],
    ['SELL HOLD', 'AUX_TRIGGER_BUFFER_BLOCK 1/2', '_015', 'hold'],
    ['SELL TRIGGER', 'HARD_STOP_LOSS_1.7PCT | pnl=-2.10%', '_004', 'pass'],
    ['SELL TRIGGER', 'TP1_PARTIAL_40PCT_1.20PCT_SURGE', '_005', 'pass'],
    ['SELL TRIGGER', 'TP2_SURGE_LADDER_3PCT', '_006', 'pass'],
    ['SELL TRIGGER', 'TP3_SURGE_LADDER_5PCT', '_006', 'pass'],
    ['SELL TRIGGER', 'PROFIT_LOCK_100PCT_GIVEBACK_0.4PCT', '_007', 'pass'],
    ['SELL TRIGGER', 'PROFIT_LOCK_REST_BREAKEVEN', '_007', 'pass'],
    ['SELL TRIGGER', 'ATR_TAKE_PROFIT_3.0x', '_008', 'pass'],
    ['SELL TRIGGER', 'POST_BUY_ENTRY_DROP_1.0%', '_009', 'pass'],
    ['SELL TRIGGER', 'BREAKEVEN_FAIL_30MIN', '_010', 'pass'],
    ['SELL TRIGGER', 'NO_TREND_EXIT_40MIN', '_011', 'pass'],
    ['SELL TRIGGER', 'ATR_STOP_LOSS_1.5x', '_012', 'pass'],
    ['SELL TRIGGER', 'TRAILING_STOP_GIVEBACK_0.8%', '_013', 'pass'],
    ['SELL TRIGGER', 'TP_EXTENSION_TRAIL_1.0%', '_013', 'pass'],
    ['SELL TRIGGER', 'AUX_REVERSAL_SCORE_4', '_015', 'pass'],
    ['SELL TRIGGER', 'LIVE_PRICE_BB_DOWN_CROSS_CONFIRMED_2', '_015', 'pass'],
    ['SELL TRIGGER', 'PEAK_NEXT_BAR_BEARISH_0.5%', '_003', 'pass'],
    ['SELL TRIGGER', 'qty=17 | reason=REGULAR_CLOSE_SESSION_FORCE_CLOSE_ALL_1520', 'SESSION_CLOSE', 'pass'],
    ['SELL FILLED', 'filled=17/17 | price=28,511 | remaining=0 | pnl=-2.10% | reason=HARD_STOP_LOSS_1.7PCT', 'ORDER', 'pass'],
    // 2026-11-04 unknown-list leftovers (real lines)
    ['SELL EVAL', 'OK AUX_REVERSAL_SCORE_3 | 11:14:10 | LIVE 22,550 | BB 21945.0->21940.0 | RSI=48.5 SIG=46.7', '_015', 'pass'],
    ['SELL EVAL', 'OK LIVE_PRICE_BB_DOWN_CROSS_CONFIRMED_2 | 10:14:00 | LIVE 30,100', '_015', 'pass'],
  ];
  for (const [tag, rest, cond, result] of sellCases) {
    it(`${tag} ${rest.slice(0, 40)} -> ${cond}`, () => {
      const out = classify(tag, rest);
      expect(out.kind).toBe('event');
      if (out.kind !== 'event') return;
      expect(out.ev.side).toBe('sell');
      expect(out.ev.condKey).toBe(cond);
      expect(out.ev.result).toBe(result);
    });
  }

  it('keeps unknown reasons as unknown (never guesses)', () => {
    expect(classify('REJECT', 'SOME_NEW_GATE_42').kind).toBe('unknown');
    expect(classify('NEW TAG', 'whatever').kind).toBe('unknown');
    for (const [tag, rest] of [
      ['CHECK', 'bars=9 live=116,800  bar_close=116,900 | confirmed_bar=08:27:00 cutoff=08:27:00 bar_age=9'],
      ['BAR_SKIP', 'INTRABAR_RSI_79.6_OUT_OF_45-75 | using confirmed 3min bar instead'],
      ['BAR_SKIP', 'INTRABAR_RSI_66.5_EXT_COND_NOT_MET | using confirmed 3min bar instead'],
    ]) {
      const o = classify(tag, rest);
      expect(o.kind).toBe('event');
      if (o.kind === 'event') expect(o.ev).toMatchObject({ condKey: 'PREP', result: 'info', sub: 'status' });
    }
    expect(classify('WARMUP', 'ON | prior_day=20261104 1min=180 3min=59').kind).toBe('ignore');
  });
});

const BUY_SELL_SAMPLE = [
  '2026-11-04 09:08:12 [INFO] [BUY SUBMIT  ] 159010_아스플로   | qty=8 | price=29,050 | market | KRX | order_no=0003529700 | reason=TRIPLE_CROSS_X',
  '2026-11-04 09:09:26 [INFO] ==============================================================================================================',
  '2026-11-04 09:09:26 [INFO] >>> 159010_아스플로 Buy - reason=TRIPLE_CROSS_1MIN_MA5_ABOVE_MA20+TICK120_GOLDEN_CROSS+HYBRID_3MIN_CTX_SCORE_12 signal=None live=29,050 bb_mid=28485.0',
  '2026-11-04 09:09:26 [INFO] *** 매수시각=2026-11-04 09:07:56 | 매수가격=29,124 | 매수수량=17',
  '2026-11-04 09:15:56 [INFO] >>> 159010_아스플로 Sell - 수익금액=-10,413원 | 수익율=-2.10% | reason=HARD_STOP_LOSS_1.7PCT exch=KRX',
  '2026-11-04 09:15:56 [INFO] *** 매수시각=2026-11-04 09:07:56 | 매수가격=29,124 | 매수수량=17',
  '2026-11-04 09:15:56 [INFO] *** 매도시각=2026-11-04 09:15:56 | 매도가격=28,511 | 매도수량=17',
  '2026-11-04 10:50:37 [INFO] [REENTRY LIVE] 017900_광전자    (광전자) | BUY qty=55 price=8,970 used=1/1 | reason=X',
];

describe('(c) buy_sell trade blocks', () => {
  it('groups >>> lines with their *** lines', () => {
    const e = new DayEngine('20261104', conditions);
    e.feedBuySellLines(BUY_SELL_SAMPLE);
    const t = e.getTrades();
    expect(t).toHaveLength(2);
    expect(t[0]).toMatchObject({ code: '159010', side: 'BUY', price: 29124, qty: 17 });
    expect(fmtKstDateTime(t[0].ts)).toBe('2026-11-04 09:07:56');
    expect(t[1]).toMatchObject({ side: 'SELL', price: 28511, qty: 17, pnlKrw: -10413, pnlPct: -2.1, condKey: '_004', buyPrice: 29124 });
    const snap = e.snapshot();
    const s = snap.symbols.find((x) => x.code === '159010')!;
    expect(s.position).toBeUndefined();
    expect(s.realizedKrw).toBe(-10413);
  });
});

const MAIN_SAMPLE = [
  '2026-11-04 08:30:00,001 [INFO] WATCH | 159010 | 아스플로 | NXT=False',
  L('08:59:00', 'REJECT', '159010_아스플로   | TRIPLE_CROSS_MISSING_TICK_ABSTAIN_NO_FILE | GATES x'),
  L('09:01:00', 'REJECT', '159010_아스플로   | SESSION_OPEN_WARMUP | GATES x'),
  L('09:05:00', 'REJECT', '159010_아스플로   | HYBRID_3MIN_CTX_LOW_ENTRY_ATR_0.4%_LT_0.6% | GATES x | STEPS 1min_trigger(P) min_entry_atr_volatility(F) min_liquidity_safety(-)'),
  L('09:06:00', 'EDGE AI', '159010_아스플로   | p=0.372 thr=0.310 pass mode=live'),
  L('09:06:00', 'BUY HOLD', '159010_아스플로   | reason=WAIT_NEXT_POLL_CONFIRM | count=1/2'),
  L('09:08:12', 'BUY EVAL', '159010_아스플로   | OK TRIPLE_CROSS_X | 09:07:56 | LIVE 29,050'),
  L('09:08:12', 'BUY SUBMIT', '159010_아스플로   | qty=8 | price=29,050'),
  L('09:10:00', 'SELL HOLD', '159010_아스플로   | AUX_BLOCKED_SCORE_3_PNL_0.20%_LT_0.50%'),
  L('09:15:56', 'SELL TRIGGER', '159010_아스플로   | HARD_STOP_LOSS_1.7PCT'),
  L('09:16:00', 'REJECT', '159010_아스플로   | BRAND_NEW_GATE_1'),
];

function runEngine(chunks: Uint8Array[]): string {
  const e = new DayEngine('20261104', conditions);
  const lb = new LineBuffer();
  for (const c of chunks) e.feedMainLines(lb.push(c));
  const snap = e.snapshot();
  return JSON.stringify({ ...snap, generatedAt: 0, tl: e.timeline('159010').events.map((x) => [x.condKey, x.result]) });
}

describe('engine aggregation', () => {
  it('counts blocks, passes, pre-open blocks and unknowns', () => {
    const e = new DayEngine('20261104', conditions);
    e.feedMainLines(MAIN_SAMPLE);
    const snap = e.snapshot();
    expect(snap.buyStats._009.preOpenBlock).toBe(1);
    expect(snap.buyStats._009.block).toBe(0);
    expect(snap.buyStats._002.block).toBe(1);
    expect(snap.buyStats._012.block).toBe(1);
    // in-session polls that got past _001: _002 reject, _012 reject, _022 hold, EVAL OK
    expect(snap.buyStats._001.pass).toBe(4);
    expect(snap.buyStats._022.hold).toBe(1);
    const s = snap.symbols[0];
    expect(s.name).toBe('아스플로');
    expect(s.furthestOrderToday).toBe(conditions.buy.length);
    expect(s.lastEval?.condKey).toBe('ORDER');
    expect(s.lastSell?.condKey).toBe('_004');
    expect(snap.sellStats._015.hold).toBe(1);
    expect(snap.unknown).toHaveLength(1);
  });
});

describe('status events ([CHECK] / [BAR_SKIP])', () => {
  it('keeps at most one per minute, none right after another event, and leaves the stats alone', () => {
    const e = new DayEngine('20261104', conditions);
    const C = (t: string) => L(t, 'CHECK', '159010_아스플로   | bars=9 live=29,000 bar_close=29,000 | confirmed_bar=08:27:00');
    const B = (t: string) => L(t, 'BAR_SKIP', '159010_아스플로   | INTRABAR_MFI_36.4_OUT_OF_50-75 | using confirmed 3min bar instead');
    e.feedMainLines([
      C('08:10:00'), // kept (first event)
      B('08:10:20'), // dropped (< 60s)
      C('08:10:59'), // dropped
      C('08:11:00'), // kept
      L('08:11:30', 'REJECT', '159010_아스플로   | SESSION_OPEN_WARMUP | GATES x'),
      C('08:12:00'), // dropped (30s after the REJECT)
      B('08:12:40'), // kept
    ]);
    const tl = e.timeline('159010').events.map((x) => [x.tag, x.condKey, x.result]);
    expect(tl).toEqual([
      ['CHECK', 'PREP', 'info'],
      ['CHECK', 'PREP', 'info'],
      ['REJECT', '_002', 'fail'],
      ['BAR_SKIP', 'PREP', 'info'],
    ]);
    const snap = e.snapshot();
    expect(snap.unknown).toHaveLength(0);
    expect(snap.symbols[0].evalCount).toBe(1);
  });
});

describe('(d)(e) incremental reads', () => {
  const bytes = new TextEncoder().encode(MAIN_SAMPLE.join('\n') + '\n');
  it('same result when fed in two pieces (split inside a multi-byte character)', () => {
    const whole = runEngine([bytes]);
    // find a split point inside a Korean character (3-byte UTF-8)
    let cut = bytes.indexOf(0xec, 200);
    if (cut < 0) cut = 300;
    expect(runEngine([bytes.slice(0, cut + 1), bytes.slice(cut + 1)])).toBe(whole);
    for (const n of [1, 7, 100, 333]) {
      const parts: Uint8Array[] = [];
      for (let i = 0; i < bytes.length; i += n) parts.push(bytes.slice(i, i + n));
      expect(runEngine(parts)).toBe(whole);
    }
  });
  it('holds back an incomplete last line until the newline arrives', () => {
    const lb = new LineBuffer();
    const enc = new TextEncoder();
    expect(lb.push(enc.encode('line one\nline tw'))).toEqual(['line one']);
    expect(lb.pending).toBe(7);
    expect(lb.push(enc.encode('o\r\n'))).toEqual(['line two']);
    expect(lb.pending).toBe(0);
  });
});

describe('symbol list (2026-11-05 log changes)', () => {
  it('parses an emoji-prefixed tag ([🔴HOLD SKIP ])', () => {
    const p = parseMainLine('2026-11-05 10:20:30,767 [INFO]   [🔴HOLD SKIP ] 033780_KT&G       | NOT_TODAY_BUY_POSITION');
    expect(p.kind).toBe('tagged');
    if (p.kind !== 'tagged') return;
    expect(p.tag).toBe('HOLD SKIP');
    expect(p.code).toBe('033780');
    expect(p.name).toBe('KT&G');
    const c = classify(p.tag, p.rest);
    expect(c).toMatchObject({ kind: 'event', ev: { side: 'sell', condKey: 'PREP', result: 'info', reason: 'NOT_TODAY_BUY_POSITION' } });
  });

  it('drops the _buy_sell suffix of per-symbol file names', () => {
    expect(classifyLogFile('20261105_034730_SK_buy_sell.txt', '20261105')).toEqual({ kind: 'symbol', code: '034730', name: 'SK' });
    expect(classifyLogFile('20261105_102780_KODEX 삼성그룹_buy_sell.txt', '20261105')).toMatchObject({ name: 'KODEX 삼성그룹' });
    expect(classifyLogFile('20261104_159010_아스플로.txt', '20261104')).toMatchObject({ name: '아스플로' });
  });

  it('WATCH name wins; [WARMUP] alone does not create a symbol', () => {
    const e = new DayEngine('20261105', conditions);
    e.feedMainLines([
      '2026-11-05 08:32:45,008 [INFO] WATCH | 034730 | SK | NXT=True',
      '2026-11-05 09:01:47,404 [INFO]   [WARMUP      ] 069500 | OFF | prior_day=20261104 close=89,410',
      '2026-11-05 09:01:48,404 [INFO]   [WARMUP      ] 034730 | ON | prior_day=20261104 1min=180 3min=59',
    ]);
    e.setName('034730', 'SK_buy_sell');
    const snap = e.snapshot();
    expect(snap.symbols.map((s) => s.code)).toEqual(['034730']);
    expect(snap.symbols[0].name).toBe('SK');
  });

  it('NXT flag comes from the WATCH line; symbols without one have none', () => {
    const e = new DayEngine('20261112', conditions);
    e.feedMainLines([
      '2026-11-12 07:58:01,000 [INFO] WATCH | 010060 | OCI홀딩스 | NXT=True',
      '2026-11-12 07:58:01,001 [INFO] WATCH | 003380 | 하림지주 | NXT=False',
      '2026-11-12 07:58:01,002 [INFO] WATCH | 159010 | 아스플로 | x',
    ]);
    const by = Object.fromEntries(e.snapshot().symbols.map((s) => [s.code, s.nxt]));
    expect(by).toEqual({ '010060': true, '003380': false, '159010': undefined });
  });

  it('r003 restart: a symbol removed from r004 leaves the board; held symbols say so (2026-11-13)', () => {
    const e = new DayEngine('20261113', conditions);
    const T = (time: string, tag: string, body: string) => `2026-11-13 ${time},000 [INFO]   [${tag.padEnd(12)}] ${body}`;
    e.feedMainLines([
      '2026-11-13 07:51:21,900 [INFO] R003 START | initializing live executor',
      '2026-11-13 07:51:28,008 [INFO] WATCH | 251340 | KODEX 코스닥150선물인버스 | NXT=False',
      '2026-11-13 07:51:28,009 [INFO] WATCH | 068270 | 셀트리온 | NXT=True',
      '2026-11-13 07:51:28,010 [INFO] WATCH | 018260 | 삼성에스디에스 | NXT=True',
    ]);
    expect(e.snapshot().symbols.map((s) => [s.code, s.watch])).toEqual([['018260', 'active'], ['068270', 'active'], ['251340', 'active']]);
    // 251340 deleted in the watchlist editor, r003 restarted
    e.feedMainLines([
      '2026-11-13 07:56:21,905 [INFO] R003 START | initializing live executor',
      '2026-11-13 07:56:27,578 [INFO] WATCH | 068270 | 셀트리온 | NXT=True',
      '2026-11-13 07:56:27,579 [INFO] WATCH | 018260 | 삼성에스디에스 | NXT=True',
      T('08:00:00', 'WARN', 'account holdings not in watchlist: 033780 - not managed by the bot (no sell evaluation, no session close)'),
      '2026-11-13 08:00:00,334 [INFO]   [🔴HOLD SKIP ] 018260_삼성에스~  | NOT_TODAY_BUY_POSITION',
      T('08:00:05', 'ACT GRADUATE', '018260_삼성에스~  | reason=POSITION_OPENED | active=7 backup=0'),
    ]);
    let by = Object.fromEntries(e.snapshot().symbols.map((s) => [s.code, [s.watch, s.held]]));
    expect(by).toEqual({ '018260': ['graduated', 'carried'], '033780': ['unknown', 'unmanaged'], '068270': ['active', undefined] });
    // second restart: no [ACT GRADUATE] is logged again, the symbol stays graduated
    e.feedMainLines([
      '2026-11-13 08:37:01,246 [INFO] R003 START | initializing live executor',
      '2026-11-13 08:37:06,957 [INFO] WATCH | 068270 | 셀트리온 | NXT=True',
      '2026-11-13 08:37:06,958 [INFO] WATCH | 018260 | 삼성에스디에스 | NXT=True',
      '2026-11-13 08:37:07,210 [INFO]   [🔴HOLD SKIP ] 018260_삼성에스~  | NOT_TODAY_BUY_POSITION',
    ]);
    by = Object.fromEntries(e.snapshot().symbols.map((s) => [s.code, [s.watch, s.held]]));
    expect(by['018260']).toEqual(['graduated', 'carried']);
    expect(by['068270']).toEqual(['active', undefined]);
    expect(by['251340']).toBeUndefined();
    // the holding is gone once its lines stop (sold by hand): 4 minutes later it is no longer 'carried'
    e.feedMainLines([T('08:41:30', 'WL SPLIT', 'active=7 backup=0 total=8')]);
    expect(e.snapshot().symbols.find((s) => s.code === '018260')?.held).toBeUndefined();
  });

  it('a carried holding stays 보유 while r003 skips it outside its session', () => {
    const e = new DayEngine('20261113', conditions);
    const T = (t: string, tag: string, rest: string) => `2026-11-13 ${t},000 [INFO]   [${tag.padEnd(12)}] ${rest}`;
    e.feedMainLines([
      '2026-11-13 15:00:00,000 [INFO] WATCH | 018260 | 삼성에스디에스 | NXT=False',
      '2026-11-13 15:00:01,000 [INFO] WATCH | 068270 | 셀트리온 | NXT=True',
      '2026-11-13 15:19:50,000 [INFO]   [🔴HOLD SKIP ] 018260_삼성에스~  | NOT_TODAY_BUY_POSITION',
      // after the regular close: no HOLD SKIP any more, only the session skip - other symbols keep logging
      T('15:31:00', 'SKIP', '018260_삼성에스~  | can_trade_code_now=False | time=15:31:00 nxt=False'),
      T('15:40:00', 'SKIP', '018260_삼성에스~  | can_trade_code_now=False | time=15:40:00 nxt=False'),
      T('15:41:00', 'SKIP', '068270_셀트리온   | can_trade_code_now=False | time=15:41:00 nxt=True'),
    ]);
    const by = Object.fromEntries(e.snapshot().symbols.map((s) => [s.code, s.held]));
    expect(by['018260']).toBe('carried');
    expect(by['068270']).toBeUndefined(); // a session skip alone never makes a symbol a holding
  });

  it('a bot buy that was sold by hand is no longer held (no sell in the trade log)', () => {
    const buy = (t: string, px: string, q: number) => [
      `2026-11-13 ${t} [INFO] >>> 222800_심텍 Buy - reason=TRIPLE_CROSS_1MIN_MA5_ABOVE_MA20 signal=None live=${px} bb_mid=1.0`,
      `2026-11-13 ${t} [INFO] *** 매수시각=2026-11-13 ${t} | 매수가격=${px} | 매수수량=${q}`,
    ];
    const held = (e: DayEngine) => e.snapshot().symbols.find((s) => s.code === '222800')?.position;
    const e = new DayEngine('20261113', conditions);
    e.feedMainLines(['2026-11-13 09:36:16,621 [INFO] WATCH | 222800 | 심텍 | NXT=True']);
    e.feedBuySellLines(buy('09:48:50', '127,267', 3));
    expect(held(e)?.qty).toBe(3);
    // the user sells in the MTS; r003 sees the position gone and puts the symbol back on watch
    e.feedMainLines(['2026-11-13 11:47:49,664 [INFO]   [ACT REENTER ] 222800_심텍       | mode=live bot=True filled=True used=0/10 last_exit_profit=False | active=14 backup=0']);
    expect(held(e)).toBeUndefined();
    expect(e.snapshot().symbols.find((s) => s.code === '222800')?.watch).toBe('active');
    // a later bot buy is a new position with only its own quantity
    e.feedBuySellLines(buy('13:10:00', '128,000', 2));
    expect(held(e)).toMatchObject({ qty: 2, buyPrice: 128000 });
    // the ledger line closes it as well (re-entry limit used up: no ACT REENTER); a partial drop does not
    e.feedMainLines(['2026-11-13 13:20:00,000 [INFO]   [BOT LEDGER  ] 222800_심텍 | account=2->1 bot=2->1']);
    expect(held(e)?.qty).toBe(2);
    e.feedMainLines(['2026-11-13 13:30:00,000 [INFO]   [BOT LEDGER  ] 222800_심텍 | account=1->0 bot=1->0']);
    expect(held(e)).toBeUndefined();
  });

  it('a holding bought by hand today is held as manual (AUTO_SELL_SCOPE=bot_only)', () => {
    const e = new DayEngine('20261113', conditions);
    e.feedMainLines([
      '2026-11-13 10:00:00,000 [INFO] WATCH | 010060 | OCI홀딩스 | NXT=True',
      '2026-11-13 10:00:05,000 [INFO]   [🔴HOLD SKIP ] 010060_OCI홀딩스  | NOT_BOT_POSITION (bought outside the bot - sell left to the user)',
      '2026-11-13 10:00:06,000 [INFO]   [BOT LEDGER  ] 010060_OCI홀딩스 | account=0->5 bot=0->0',
      '2026-11-13 10:00:07,000 [INFO]   [SELL LIMIT  ] 010060_OCI홀딩스 | AUTO_SELL_SCOPE=bot_only | requested=5 bot=0 account=5 | reason=X',
    ]);
    const s = e.snapshot().symbols.find((x) => x.code === '010060');
    expect(s?.held).toBe('manual');
    expect(s?.lastEval).toBeUndefined(); // the ledger / limit notices are not buy evaluations
  });

  it('a symbol with evaluations stays on the board as removed after it leaves the watchlist', () => {
    const e = new DayEngine('20261104', conditions);
    e.feedMainLines([
      '2026-11-04 08:50:00,000 [INFO] R003 START | initializing live executor',
      '2026-11-04 08:50:05,000 [INFO] WATCH | 159010 | 아스플로 | NXT=True',
      ...MAIN_SAMPLE,
      '2026-11-04 12:00:00,000 [INFO] R003 START | initializing live executor',
    ]);
    const s = e.snapshot().symbols.find((x) => x.code === '159010');
    expect(s?.watch).toBe('removed');
  });
});

describe('server key remap (app / server numbering gap)', () => {
  // a server still on the numbering before 2026-11-08: sell profit lock _023, reversal _022, buy trigger _008
  const cond = (order: number, no: number, func: string) => ({ order, no, func, stage: 'EXIT', title: func, description: '' });
  const oldDoc = {
    generated_at: 'x',
    buy: [cond(0, 1, '_001_entry_time_window'), cond(1, 8, '_008_hybrid_1min_trigger'), cond(2, 14, '_014_min_entry_atr_volatility')],
    sell: [cond(0, 4, '_004_hard_stop_loss'), cond(1, 23, '_023_profit_lock'), cond(2, 22, '_022_shared_reversal_sell')],
  } as unknown as ConditionsDoc;

  it('maps app keys to the server numbers through the function names', () => {
    const sell = keyRemap(oldDoc, 'sell');
    expect(remapKey(sell, '_007')).toBe('_023');
    expect(remapKey(sell, '_015')).toBe('_022');
    expect(remapKey(sell, '_004')).toBe('_004');
    expect(remapKey(sell, 'ORDER')).toBe('ORDER');
    const buy = keyRemap(oldDoc, 'buy');
    expect(remapKey(buy, '_009/trigger')).toBe('_008/trigger');
    expect(remapKey(buy, '_012')).toBe('_014');
  });

  it('stub or missing functions keep the app key', () => {
    const stub = { generated_at: 'x', buy: [cond(0, 2, '_002')], sell: [] } as unknown as ConditionsDoc;
    expect(keyRemap(stub, 'buy').size).toBe(0);
    expect(keyRemap(null, 'sell').size).toBe(0);
  });

  it('engine events and sell trades use the server keys', () => {
    const e = new DayEngine('20261104', oldDoc);
    e.feedMainLines([
      L('09:05:00', 'REJECT', '159010_아스플로   | HYBRID_3MIN_CTX_LOW_ENTRY_ATR_0.4%_LT_0.6% | GATES x'),
      L('09:10:00', 'SELL HOLD', '159010_아스플로   | AUX_BLOCKED_SCORE_3_PNL_0.20%_LT_0.50%'),
    ]);
    const snap = e.snapshot();
    expect(snap.buyStats._014.block).toBe(1);
    expect(snap.sellStats._022.hold).toBe(1);
  });
});

describe('timeline cap (2026-11-17)', () => {
  it('keeps the whole day by thinning repeats instead of cutting the oldest events', () => {
    const e = new DayEngine('20261104', conditions, { timelineCap: 200 });
    const lines: string[] = [];
    // a reject every 2 s from 09:00 to 11:00 (3600 events), one EVAL OK at 09:30
    for (let sec = 9 * 3600; sec < 11 * 3600; sec += 2) {
      const hh = String(Math.floor(sec / 3600)).padStart(2, '0');
      const mm = String(Math.floor((sec % 3600) / 60)).padStart(2, '0');
      const ss = String(sec % 60).padStart(2, '0');
      lines.push(L(`${hh}:${mm}:${ss}`, 'REJECT', '159010_아스플로   | TICK_LOW_DENSITY_12_LT_30'));
      if (sec === 9 * 3600 + 1800) lines.push(L('09:30:00', 'BUY EVAL', '159010_아스플로   | OK TRIPLE_CROSS_1MIN_MA5_ABOVE_MA20 | 09:30:00 | LIVE 29,050 | x'));
    }
    e.feedMainLines(lines);
    const ev = e.timeline('159010').events;
    expect(ev.length).toBeLessThanOrEqual(200);
    const kst = (t: number) => new Date(t + 9 * 3600e3).toISOString().slice(11, 19);
    expect(kst(ev[0].ts)).toBe('09:00:00');
    expect(kst(ev[ev.length - 1].ts)).toBe('10:59:58');
    expect(ev.some((x) => x.condKey === 'ORDER')).toBe(true);
    // the stats still count every reject
    expect(e.snapshot().buyStats._009.block).toBe(3600);
  });

  it('[2026-11-24] scheduled liquidation lines ([REG CLS *] / [NXT CLS *]) -> SESSION_CLOSE row, not unknown', () => {
    const p = parseMainLine('2026-11-24 15:20:03,456 [INFO]   [REG CLS SKIP] 053610_프로텍 | NOT_TODAY_BUY_POSITION');
    expect(p.kind).toBe('tagged');
    if (p.kind !== 'tagged') return;
    expect(p.code).toBe('053610');
    expect(classify(p.tag, p.rest)).toMatchObject({ kind: 'event', ev: { side: 'sell', condKey: 'SESSION_CLOSE', result: 'info', reason: 'NOT_TODAY_BUY_POSITION' } });
    expect(classify('REG CLS HOLD', 'KEEP | price=1,000 buy=900')).toMatchObject({ kind: 'event', ev: { condKey: 'SESSION_CLOSE', result: 'hold' } });
    expect(classify('NXT CLS MISS', 'DEADLINE_PASSED now=20:00:00.1')).toMatchObject({ kind: 'event', ev: { condKey: 'SESSION_CLOSE', result: 'fail' } });
    expect(classify('REG CLS DEFR', 'NXT_SESSION_CLOSE_AT 19:59:00')).toMatchObject({ kind: 'event', ev: { condKey: 'SESSION_CLOSE', result: 'info' } });
  });
});

describe('[2026-11-30] [TARGET] not-a-target line', () => {
  it('rule line -> PREP fail NOT_RULE_TARGET; [2026-12-01] other methods notes are ignored (not unknown)', () => {
    expect(classify('TARGET', 'rule 대상 종목 아님 - 신규 매수 평가 안 함')).toMatchObject({ kind: 'event', ev: { side: 'buy', condKey: 'PREP', result: 'fail', reason: 'NOT_RULE_TARGET' } });
    expect(classify('TARGET', 'vwap 대상 종목 아님 - 신규 매수 평가 안 함')).toMatchObject({ kind: 'ignore' });
  });
  it('a real log line reaches classify with tag TARGET', () => {
    const p = parseMainLine('2026-11-30 08:03:31,820 [INFO]   [TARGET      ] 086520_에코프로   | rule 대상 종목 아님 - 신규 매수 평가 안 함');
    expect(p).toBeTruthy();
    expect(JSON.stringify(p)).toContain('TARGET');
  });
});

describe('[2026-12-07] [TARGET] rule regular buy close line', () => {
  it('-> PREP fail RULE_BUY_CLOSED HH:MM, explained in Korean', () => {
    expect(classify('TARGET', 'rule 정규장 신규 매수 마감 09:35 이후 - 신규 매수 평가 안 함 (RULE_REGULAR_NO_BUY_AFTER)')).toMatchObject({
      kind: 'event',
      ev: { side: 'buy', condKey: 'PREP', result: 'fail', reason: 'RULE_BUY_CLOSED 09:35' },
    });
    expect(reasonKo('RULE_BUY_CLOSED 09:35')).toContain('09:35 이후');
  });
});

describe('[2026-11-30] [WL SPLIT] backup_codes', () => {
  it('marks the backup symbols, a later split replaces them, [ACT PROMOTE] makes one active', () => {
    const e = new DayEngine('20261130', conditions);
    e.feedMainLines([
      '2026-11-30 07:55:43,997 [INFO]   [WL SPLIT    ] active=2 backup=1 total=3 | backup_codes=417200',
      '2026-11-30 07:55:57,702 [INFO] WATCH | 417200 | LS머트리얼즈 | NXT=False',
      '2026-11-30 07:55:57,703 [INFO] WATCH | 005930 | 삼성전자 | NXT=True',
      '2026-11-30 07:55:57,704 [INFO] WATCH | 000660 | SK하이닉스 | NXT=True',
    ]);
    const w = (code: string) => e.snapshot().symbols.find((s) => s.code === code)?.watch;
    expect([w('417200'), w('005930')]).toEqual(['backup', 'active']);
    e.feedMainLines(['2026-11-30 07:55:58,727 [INFO]   [WL SPLIT    ] 대상 종목 지정 반영 | active=2 backup=1 (어느 방식의 대상도 아님 0 - 대기열 뒤) | backup_codes=000660']);
    expect([w('417200'), w('000660')]).toEqual(['active', 'backup']);
    e.feedMainLines(['2026-11-30 09:30:00,000 [INFO]   [ACT PROMOTE ] 000660_SK하이닉스 | active=2 backup=0']);
    expect(w('000660')).toBe('active');
  });
});
