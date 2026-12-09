/**
 * Update log
 * - [2026-12-09] type=test - 매매 시간 프리 | 정규장 | 애프터 (user 2026-12-09): parseNxt reads *_NXT_PRE_TRADING / *_REGULAR_TRADING
 *   (only when all three of a kind are there), methodSessionsOf / methodSessionsRunning (older server: 프리 = 애프터, 정규장 on),
 *   sessionChanges (every method's keys, the common switches follow), sessionsKo
 */

import { describe, expect, it } from 'vitest';
import {
  NXT_ALL_KEYS,
  NXT_KEY,
  NXT_METHOD_KEYS,
  NXT_PRE_KEYS,
  NXT_TRADE_KEY,
  REGULAR_KEYS,
  methodSessionsOf,
  methodSessionsRunning,
  parseNxt,
  sameSessions,
  sessionChanges,
  sessionsKo,
  type MethodSessions,
  type NxtMethod,
} from '../../src/bot/shared/control';

const flag = (effective: boolean, running: boolean | null = null) => ({ base: effective, override: null, has_override: false, effective, running, pending: false });
const M: NxtMethod[] = ['rule', 'edge', 'vwap'];

/** a server answer; pre / regular omitted = an older server */
const mk = (o: { session?: boolean; trade?: boolean; after?: boolean; pre?: boolean | null; regular?: boolean | null; running?: boolean }) => {
  const { session = true, trade = true, after = true, pre = false, regular = true, running = false } = o;
  const values: Record<string, unknown> = {
    [NXT_KEY]: flag(session, running ? session : null),
    [NXT_TRADE_KEY]: flag(trade, running ? trade : null),
  };
  for (const m of M) {
    values[NXT_METHOD_KEYS[m]] = flag(after, running ? after : null);
    if (pre !== null) values[NXT_PRE_KEYS[m]] = flag(pre, running ? pre : null);
    if (regular !== null) values[REGULAR_KEYS[m]] = flag(regular, running ? regular : null);
  }
  return parseNxt({ values });
};
const all = (s: MethodSessions) => Object.fromEntries(M.map((m) => [m, s])) as Record<NxtMethod, MethodSessions>;

describe('매매 시간 프리 | 정규장 | 애프터', () => {
  it('the read asks for every key', () => {
    for (const m of M) {
      expect(NXT_ALL_KEYS).toContain(NXT_METHOD_KEYS[m]);
      expect(NXT_ALL_KEYS).toContain(NXT_PRE_KEYS[m]);
      expect(NXT_ALL_KEYS).toContain(REGULAR_KEYS[m]);
    }
    expect(NXT_ALL_KEYS).toContain(NXT_KEY);
    expect(NXT_ALL_KEYS).toContain(NXT_TRADE_KEY);
  });

  it('defaults (정규장 + 애프터) read back as such', () => {
    const n = mk({});
    expect(n?.pre?.rule.effective).toBe(false);
    expect(n?.regular?.vwap.effective).toBe(true);
    for (const m of M) expect(methodSessionsOf(n, m)).toEqual({ pre: false, regular: true, after: true });
    expect(sessionsKo(methodSessionsOf(n, 'rule'))).toBe('정규장 + 애프터');
  });

  it('the common switches turn 프리 / 애프터 off, never 정규장', () => {
    for (const n of [mk({ session: false, pre: true }), mk({ trade: false, pre: true })]) {
      expect(methodSessionsOf(n, 'edge')).toEqual({ pre: false, regular: true, after: false });
    }
  });

  it('an older server: 프리 = 애프터 and 정규장 on; a partial set of keys is ignored', () => {
    const n = mk({ pre: null, regular: null });
    expect(n?.pre).toBeUndefined();
    expect(n?.regular).toBeUndefined();
    expect(methodSessionsOf(n, 'rule')).toEqual({ pre: true, regular: true, after: true });
    const partial = parseNxt({ values: { [NXT_KEY]: flag(true), [NXT_PRE_KEYS.rule]: flag(true) } });
    expect(partial?.pre).toBeUndefined();
    expect(methodSessionsOf(null, 'rule')).toEqual({ pre: false, regular: true, after: false });
  });

  it('running: as the r003 uses them, null when it does not say', () => {
    expect(methodSessionsRunning(mk({}), 'rule')).toBeNull();
    expect(methodSessionsRunning(mk({ running: true, pre: true, regular: false }), 'vwap')).toEqual({ pre: true, regular: false, after: true });
    expect(methodSessionsRunning(mk({ running: true, session: false, pre: true }), 'vwap')).toEqual({ pre: false, regular: true, after: false });
  });

  it('sessionChanges writes every method and keeps the common switches in step', () => {
    const n = mk({ session: false, trade: false, after: false })!;
    const c = sessionChanges(n, all({ pre: false, regular: true, after: true }));
    for (const m of M) {
      expect(c[NXT_METHOD_KEYS[m]]).toBe(true);
      expect(c[NXT_PRE_KEYS[m]]).toBe(false);
      expect(c[REGULAR_KEYS[m]]).toBe(true);
    }
    expect(c[NXT_TRADE_KEY]).toBe(true);
    expect(c[NXT_KEY]).toBe(true); // the monitoring hours come on with them
    const off = sessionChanges(mk({})!, all({ pre: false, regular: false, after: false }));
    expect(off[NXT_TRADE_KEY]).toBe(false);
    expect(off[NXT_KEY]).toBeUndefined(); // never switched off from here
    expect(off[REGULAR_KEYS.edge]).toBe(false);
  });

  it('an older server gets only the keys it knows', () => {
    const c = sessionChanges(mk({ pre: null, regular: null })!, all({ pre: true, regular: true, after: false }));
    expect(Object.keys(c).some((k) => k.includes('PRE') || k.includes('REGULAR'))).toBe(false);
    expect(c[NXT_TRADE_KEY]).toBe(true);
  });

  it('sameSessions / sessionsKo', () => {
    expect(sameSessions({ pre: true, regular: true, after: false }, { pre: true, regular: true, after: false })).toBe(true);
    expect(sameSessions({ pre: true, regular: true, after: false }, { pre: false, regular: true, after: false })).toBe(false);
    expect(sessionsKo({ pre: true, regular: true, after: true })).toBe('프리 + 정규장 + 애프터');
    expect(sessionsKo({ pre: false, regular: false, after: false })).toBe('없음');
  });
});
