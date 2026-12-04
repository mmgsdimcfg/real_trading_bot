/**
 * Update log
 * - [2026-12-04] type=test - 매매 시간 per method (user 2026-12-04): parseNxt reads RULE_ / EDGE_ / VWAP_NXT_TRADING (absent on an
 *   older server), methodNxtOn = the common switches AND the method's own (stored or as the running r003 uses it)
 */

import { describe, expect, it } from 'vitest';
import { NXT_METHOD_KEYS, NXT_TRADE_KEY, methodNxtOn, methodNxtRunning, parseNxt } from '../src/shared/control';

const flag = (effective: boolean, running: boolean | null = null) => ({ base: effective, override: null, has_override: false, effective, running, pending: false });

const mk = (session: boolean, trade: boolean, rule: boolean, edge: boolean, vwap: boolean, running = false) =>
  parseNxt({
    values: {
      ENABLE_NXT_SESSION: flag(session, running ? session : null),
      [NXT_TRADE_KEY]: flag(trade, running ? trade : null),
      [NXT_METHOD_KEYS.rule]: flag(rule, running ? !rule : null), // the running bot has the other value
      [NXT_METHOD_KEYS.edge]: flag(edge, null),
      [NXT_METHOD_KEYS.vwap]: flag(vwap, null),
    },
  });

describe('매매 시간 per method', () => {
  it('reads the three method keys', () => {
    const n = mk(true, true, true, false, true);
    expect(n?.methods?.rule.effective).toBe(true);
    expect(n?.methods?.edge.effective).toBe(false);
    expect(methodNxtOn(n, 'rule')).toBe(true);
    expect(methodNxtOn(n, 'edge')).toBe(false);
    expect(methodNxtOn(n, 'vwap')).toBe(true);
  });

  it('the common switches stay over all three', () => {
    for (const [session, trade] of [[false, true], [true, false]] as const) {
      const n = mk(session, trade, true, true, true);
      expect(['rule', 'edge', 'vwap'].some((m) => methodNxtOn(n, m as 'rule'))).toBe(false);
    }
  });

  it('running: what the running r003 uses, null when it does not say', () => {
    const n = mk(true, true, true, false, false, true);
    expect(methodNxtOn(n, 'rule')).toBe(true);
    expect(methodNxtRunning(n, 'rule')).toBe(false);
    expect(methodNxtRunning(n, 'edge')).toBeNull(); // the running bot did not report it: unknown, not the stored value
    expect(methodNxtRunning(mk(false, true, true, true, true, true), 'edge')).toBe(false); // a common switch off decides it
  });

  it('an older server: every method as the common switch', () => {
    const n = parseNxt({ values: { ENABLE_NXT_SESSION: flag(true), [NXT_TRADE_KEY]: flag(true) }, unknown: Object.values(NXT_METHOD_KEYS) });
    expect(n?.methods).toBeUndefined();
    expect(methodNxtOn(n, 'edge')).toBe(true);
    expect(methodNxtOn(null, 'rule')).toBe(false);
  });
});
