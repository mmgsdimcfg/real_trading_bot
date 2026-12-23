/*
 * Update log
 * - [2026-12-24] type=test - (user 2026-12-24 "매수 판정 부분이 종목별로 비어 있다") r003 skips the VWAP live buy evaluation of a symbol
 *   whose tick cost is at / over VWAP_LIVE_MAX_TICK_PCT (or one share over the per-order cap) and logs only "신규 매수 평가 안 함 |
 *   <why>" - no strategy_eval row. The timeline keeps that line: a ✕ dot on 공통 안전 조건 + the reason (SideTimeline.evalSkip).
 *   Lines are the ones r003 wrote on 2026-12-23 (000270 / 034730)
 */
import { describe, expect, it } from 'vitest';
import { DayEngine } from '../../src/bot/shared/engine';
import { evalSkipKo, sideTimeline } from '../../src/bot/shared/sideTimeline';

const D = '2026-12-23';
const engine = (lines: string[]) => {
  const e = new DayEngine('20261223', { buy: [], sell: [] } as never);
  e.feedMainLines([`${D} 08:50:00,000 [INFO] WATCH | 000270 | 기아 | NXT=True`, ...lines]);
  return e;
};

describe('a skipped VWAP evaluation on the timeline', () => {
  const lines = [
    `${D} 09:00:08,180 [INFO]   [VWAP LIVE   ] 000270_기아       | 신규 매수 평가 안 함 | 호가 비용 0.092% >= 상한 0.07% (VWAP_LIVE_MAX_TICK_PCT)`,
    `${D} 10:01:03,613 [INFO]   [VWAP LIVE   ] 000270_기아       | 신규 매수 평가 안 함 | 호가 비용 0.091% >= 상한 0.07% (VWAP_LIVE_MAX_TICK_PCT)`,
  ];

  it('dots on 공통 안전 조건 and the newest reason, first / last time', () => {
    const tl = sideTimeline('vwap', engine(lines).timeline('000270').strategy, []);
    const buy = tl.events.filter((e) => e.side === 'buy');
    expect(buy).toHaveLength(2);
    expect(buy.every((e) => e.condKey === 'S:before' && e.result === 'fail' && e.reason === 'EVAL_SKIP')).toBe(true);
    expect(buy[0].ko).toContain('호가 1틱이 가격의 0.092%');
    expect(tl.traced).toBe(false);
    expect(tl.evalSkip?.why).toBe('호가 비용 0.091% >= 상한 0.07% (VWAP_LIVE_MAX_TICK_PCT)');
    expect(tl.evalSkip!.lastTs - tl.evalSkip!.ts).toBe(3_655_433); // 09:00:08.180 -> 10:01:03.613
  });

  it('a replay before the line has no skip yet; another method does not take it', () => {
    const ev = engine(lines).timeline('000270').strategy;
    const first = ev.find((e) => e.kind === 'note')!.ts;
    expect(sideTimeline('vwap', ev, [], first - 1).evalSkip).toBeUndefined();
    expect(sideTimeline('vwap', ev, [], first).evalSkip?.why).toContain('0.092%');
    expect(sideTimeline('edge', ev, []).evalSkip).toBeUndefined();
  });

  it('other notes stay off the chart', () => {
    const tl = sideTimeline('vwap', engine([`${D} 09:00:08,180 [INFO]   [VWAP LIVE   ] 000270_기아       | 다른 안내 문구`]).timeline('000270').strategy, []);
    expect(tl.events).toHaveLength(0);
    expect(tl.evalSkip).toBeUndefined();
  });

  it('the reasons in words (unknown = as written)', () => {
    expect(evalSkipKo('호가 비용 0.190% >= 상한 0.07% (VWAP_LIVE_MAX_TICK_PCT)')).toBe('호가 1틱이 가격의 0.190% (상한 0.07% 이상) - 실제 매수 평가를 하지 않는 종목 (VWAP_LIVE_MAX_TICK_PCT)');
    expect(evalSkipKo('1주 가격 1,250,000원 > 1회 한도 1,000,000원')).toBe('1주 가격 1,250,000원이 1회 주문 한도 1,000,000원보다 큼 - 매수 평가를 하지 않는 종목');
    expect(evalSkipKo(' 새 사유 ')).toBe('새 사유');
  });
});
