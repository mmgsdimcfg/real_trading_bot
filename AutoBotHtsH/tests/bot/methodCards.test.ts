/*
 * Update log
 * - [2026-12-02] type=test - (user 2026-12-02) the three method cards: a method's on state / which of its pair is on, and the lock
 *   (method switches only while r003 is stopped)
 */
import { describe, expect, it } from 'vitest';
import { methodLock, methodState, ruleModeOf } from '../../src/bot/renderer/src/components/MethodCards';
import type { UnitInfo, UnitKey } from '../../src/bot/shared/methodUnits';

const u = (key: UnitKey, switchOn: boolean | null): UnitInfo =>
  ({ key, method: key.startsWith('rule') ? 'rule' : key.startsWith('edge') ? 'edge' : 'vwap', mode: key.endsWith('live') ? 'live' : 'paper', switchOn, locked: '', entryStored: null, entryRunning: null, state: 'stop', stateKo: '' }) as UnitInfo;

describe('[2026-12-02] method cards', () => {
  it('on state and the picked half of the pair', () => {
    const units = [u('rule_normal', false), u('rule_ext', true), u('edge_paper', false), u('edge_live', false), u('vwap_paper', true), u('vwap_live', false)];
    expect(methodState(units, 'rule')).toEqual({ on: true, pick: 1 });
    expect(methodState(units, 'edge')).toEqual({ on: false, pick: null });
    expect(methodState(units, 'vwap')).toEqual({ on: true, pick: 0 });
    expect(methodState([u('edge_paper', null), u('edge_live', false)], 'edge')).toEqual({ on: null, pick: null });
  });
  it('switches only while r003 is stopped', () => {
    expect(methodLock(false)).toBe('');
    expect(methodLock(true)).toMatch(/정지/);
    expect(methodLock(null)).not.toBe('');
  });
  it('detects rule paper-only and live(+paper) modes cleanly', () => {
    const paperUnits = [u('rule_normal_paper', true), u('rule_normal', false), u('rule_ext_paper', false), u('rule_ext', false)];
    expect(methodState(paperUnits, 'rule')).toEqual({ on: true, pick: 0 });
    expect(ruleModeOf(paperUnits)).toBe('paper');
    const liveUnits = [u('rule_normal_paper', false), u('rule_normal', false), u('rule_ext_paper', false), u('rule_ext', true)];
    expect(methodState(liveUnits, 'rule')).toEqual({ on: true, pick: 1 });
    expect(ruleModeOf(liveUnits)).toBe('live');
    const offUnits = [u('rule_normal_paper', false), u('rule_normal', false), u('rule_ext_paper', false), u('rule_ext', false)];
    expect(methodState(offUnits, 'rule')).toEqual({ on: false, pick: null });
    expect(ruleModeOf(offUnits)).toBeNull();
  });
});
