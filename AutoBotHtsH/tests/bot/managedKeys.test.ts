/**
 * Update log
 * - [2026-12-09] type=test - (user 2026-12-09: 설정 창과 제어 창의 중복 정리) managedKeyNote: the 운용 시간 / control tab keys are
 *   read-only in 설정 > 고급: 전체 설정값 with where to change them; any other key stays editable there
 */

import { describe, expect, it } from 'vitest';
import { managedKeyNote, NXT_ALL_KEYS, NXT_KEY } from '../../src/bot/shared/control';
import { DAY_CLOSE_KEY, EDGE_LIVE_KEY, EDGE_LIVE_LIMIT_KEYS, RULE_BUY_KEY, RULE_EXIT_KEYS, VWAP_LIVE_LIMIT_KEYS } from '../../src/bot/shared/paper';

describe('managedKeyNote', () => {
  it('monitoring hours -> 운용 시간, the other hours keys and 당일 청산 -> control 매매 시간', () => {
    expect(managedKeyNote(NXT_KEY)).toBe('위 운용 시간에서 바꿉니다');
    for (const k of NXT_ALL_KEYS.filter((k) => k !== NXT_KEY)) expect(managedKeyNote(k)).toBe('제어 탭 매매 시간에서 바꿉니다');
    expect(managedKeyNote('ENABLE_NXT_TRADING')).toBe('제어 탭 매매 시간에서 바꿉니다');
    expect(managedKeyNote(DAY_CLOSE_KEY)).toBe('제어 탭 매매 시간에서 바꿉니다');
  });
  it('method switches, exits and live limits -> their control tab section', () => {
    expect(managedKeyNote(RULE_BUY_KEY)).toMatch(/매매 방식/);
    expect(managedKeyNote(EDGE_LIVE_KEY)).toMatch(/매매 방식/);
    expect(managedKeyNote(RULE_EXIT_KEYS.tp)).toMatch(/청산 방식/);
    expect(managedKeyNote(EDGE_LIVE_LIMIT_KEYS.loss)).toMatch(/실제 주문 한도/);
    expect(managedKeyNote(VWAP_LIVE_LIMIT_KEYS.order)).toMatch(/실제 주문 한도/);
  });
  it('other r001 constants stay editable', () => {
    expect(managedKeyNote('PROFIT_LOCK_TRIGGER_PCT')).toBeNull();
    expect(managedKeyNote('RULE_REGULAR_NO_BUY_AFTER')).toBeNull();
    expect(managedKeyNote('EDGE_ONLY_TP_PCT')).toBeNull();
  });
});
