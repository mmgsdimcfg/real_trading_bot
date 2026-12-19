/**
 * Update log
 * - [2026-12-19] type=test - (user "앱에서 설정할 수 있는 메뉴") VWAP 매수 방식 (server VWAP_REBOUND_ENTRY): the control tab's parser
 */

import { describe, expect, it } from 'vitest';
import { parseVwapRebound, VWAP_REBOUND_KEY, vwapEntryOf, VWAP_ENTRY_KINDS, VWAP_ENTRY_KO } from '../../src/bot/shared/paper';
import { strategyKeys } from '../../src/bot/shared/paper';

const get = (v: Record<string, unknown>) => ({ values: { [VWAP_REBOUND_KEY]: v } });

describe('VWAP 매수 방식', () => {
  it('reads the r016 get answer (effective / running / pending)', () => {
    expect(VWAP_REBOUND_KEY).toBe('VWAP_REBOUND_ENTRY');
    expect(parseVwapRebound(get({ effective: false, running: null, pending: false }))).toEqual({ effective: 'false', running: null, pending: false });
    expect(parseVwapRebound(get({ effective: true, running: false, pending: true }))).toEqual({ effective: 'true', running: 'false', pending: true });
  });
  it('an older server without the key -> null (the card hides the picker)', () => {
    expect(parseVwapRebound({ values: {} })).toBeNull();
    expect(parseVwapRebound(get({ effective: 'true' }))).toBeNull();
    expect(parseVwapRebound(null)).toBeNull();
  });
  it('true = 저점 반등, anything else = 추세', () => {
    expect(vwapEntryOf('true')).toBe('rebound');
    expect(vwapEntryOf('false')).toBe('trend');
    expect(vwapEntryOf(null)).toBe('trend');
    expect(VWAP_ENTRY_KINDS.map((k) => VWAP_ENTRY_KO[k])).toEqual(['추세 매수', '저점 반등 매수']);
  });
  it('the VWAP settings window still lists the four rebound keys', () => {
    const keys = strategyKeys('vwap');
    for (const k of ['VWAP_REBOUND_ENTRY', 'VWAP_REBOUND_RSI_MAX', 'VWAP_REBOUND_LOOKBACK_BARS', 'VWAP_REBOUND_BELOW_VWAP_PCT']) expect(keys).toContain(k);
  });
});
