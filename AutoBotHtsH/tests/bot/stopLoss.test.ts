import { describe, expect, it } from 'vitest';
import { pctHint } from '../../src/bot/shared/control';
import { strategyKeys } from '../../src/bot/shared/paper';
import { reasonKo } from '../../src/bot/shared/reasonKo';
import { blockReasonKo } from '../../src/bot/shared/strategyEvents';
import { parseStopLoss, stopLossPending, stopLossPlan, stopMethodOf } from '../../src/bot/shared/stopLoss';

describe('손절 on / off', () => {
  it('reads r016 get, null on an older server', () => {
    expect(parseStopLoss({ values: {} })).toBeNull();
    expect(parseStopLoss(null)).toBeNull();
    const s = parseStopLoss({ values: { RULE_STOP_LOSS_ON: { effective: false, running: true }, VWAP_STOP_LOSS_ON: { effective: true, running: null } } });
    expect(s).toEqual({ rule: { effective: false, running: true }, vwap: { effective: true, running: null } });
  });
  it('tells when the running bot uses the other value', () => {
    expect([null, true, false].map((running) => stopLossPending({ effective: false, running }))).toEqual([false, true, false]);
  });
  it('stores the other value of its own key, VRM shares the VWAP one', () => {
    expect(stopLossPlan('rule', { effective: true, running: null }).set).toEqual({ RULE_STOP_LOSS_ON: false });
    expect(stopLossPlan('edge', { effective: false, running: null }).set).toEqual({ EDGE_STOP_LOSS_ON: true });
    expect(stopMethodOf('vrm')).toBe('vwap');
    expect(stopLossPlan('vwap', { effective: true, running: null }).confirm).toContain('VRM');
  });
  it('says that the last stop line stays', () => {
    expect(stopLossPlan('rule', { effective: true, running: null }).confirm).toContain('최후 손절선');
  });
  it('lists and names the account-wide buy limits', () => {
    for (const k of ['LIVE_RISK_GUARD', 'LIVE_TOTAL_DAILY_LOSS_KRW', 'LIVE_BUY_BURST_MAX', 'LAST_STOP_LOSS_PCT']) expect(strategyKeys('vwap')).toContain(k);
    for (const w of ['TOTAL_DAILY_LOSS_-101,000/-100,000', 'BUY_BURST_2/2_IN_300s', 'LOSS_STREAK_3/3', 'HELD_PRICE_UNKNOWN_005930', 'EXIT_CHECK_LATE_005930_70s/60s'])
      expect(blockReasonKo(w)).toMatch(/^[가-힣].*\(/);
    expect(pctHint('LAST_STOP_LOSS_PCT', 5)).toBe('= 5%');
    expect(reasonKo('TRIPLE_CROSS_FALLING_today_bars_6')).toContain('6개');
  });
});
