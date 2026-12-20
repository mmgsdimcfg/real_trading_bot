// [2026-12-20] 제어 탭 VWAP 회복 모멘텀 카드: server values -> state, input checks, the r016 set changes
import { describe, expect, it } from 'vitest';
import { parseVrm, VRM_FIELDS, vrmChanges, vrmError, vrmInput, vrmPendingFields, vrmSame, vrmShow, vrmTime, type VrmField } from '../../src/bot/shared/vrm';

const v = (effective: unknown, running: unknown = null, pending = false) => ({ base: effective, effective, running, pending });
const server = {
  values: {
    VRM_ENABLED: v(false),
    VRM_VWAP_GAP_MIN: v(-0.15),
    VRM_VWAP_GAP_MAX: v(1.5),
    VRM_RSI_MIN: v(55.0),
    VRM_RSI_MAX: v(75.0),
    VRM_START: v('0905'),
    VRM_END: v('1430', '1430'),
    VRM_COOLDOWN_MIN: v(30),
    VRM_MAX_BUYS_PER_SYMBOL: v(2),
    VRM_BAR_STALE_SECONDS: v(90),
  },
};
const valsOf = (o: Partial<Record<VrmField, string>>) => {
  const base: Record<VrmField, string> = { gapMin: '-0.15', gapMax: '1.5', rsiMin: '55', rsiMax: '75', start: '09:05', end: '14:30', cooldown: '30', maxBuys: '2', stale: '90' };
  const t = { ...base, ...o };
  return Object.fromEntries(VRM_FIELDS.map((f) => [f, vrmInput(f, t[f])])) as Record<VrmField, number | string | null>;
};

describe('VWAP 회복 모멘텀 control card', () => {
  it('reads the server values; an older server without the keys -> null', () => {
    const st = parseVrm(server)!;
    expect(st.enabled).toEqual({ effective: false, running: null, pending: false });
    expect(st.fields.end).toEqual({ effective: '1430', running: '1430', pending: false });
    expect(st.fields.rsiMin.effective).toBe('55');
    expect(parseVrm({ values: { VWAP_TRADE_MODE: v('paper') } })).toBeNull();
  });
  it('checks the inputs like the server', () => {
    expect(vrmTime('9:05')).toBe('0905');
    expect(vrmInput('start', '08:59')).toBeNull();
    expect(vrmInput('end', '1430')).toBe('1430');
    expect(vrmInput('maxBuys', '2.5')).toBeNull();
    expect(vrmInput('gapMin', '-0.2')).toBe(-0.2);
    expect(vrmInput('rsiMax', '101')).toBeNull();
    expect(vrmError(valsOf({ rsiMin: '80' }))).toBe('RSI 하한이 상한보다 큽니다');
    expect(vrmError(valsOf({ start: '14:30' }))).toBe('매수 시작이 끝보다 늦거나 같습니다');
    expect(vrmError(valsOf({ stale: 'x' }))).toBe('봉 지연 허용 값 확인');
    expect(vrmError(valsOf({}))).toBeNull();
  });
  it('sends only what changed', () => {
    const st = parseVrm(server)!;
    expect(vrmChanges(st, valsOf({}))).toEqual({});
    expect(vrmChanges(st, valsOf({ rsiMin: '50', end: '14:00' }))).toEqual({ VRM_RSI_MIN: 50, VRM_END: '1400' });
    expect(vrmShow('gapMax', '1.5')).toBe('+1.5%');
    expect(vrmShow('start', '0905')).toBe('09:05');
  });
  it('(Codex card review 1) an int HHMM 905 is "0905": no false change, no false restart badge', () => {
    const st = parseVrm({ values: { ...server.values, VRM_START: v(905, '0905') } })!;
    expect(st.fields.start).toEqual({ effective: '0905', running: '0905', pending: false });
    expect(vrmChanges(st, valsOf({}))).toEqual({});
    expect(vrmPendingFields(st)).toEqual([]);
  });
  it('(Codex card review 1) pending counts even when the running value is unknown', () => {
    const st = parseVrm({ values: { ...server.values, VRM_RSI_MIN: v(50, null, true), VRM_RSI_MAX: v(75.0, 75) } })!;
    expect(vrmPendingFields(st)).toEqual(['rsiMin']);
    expect(vrmSame('rsiMax', '75', '75.0')).toBe(true);
    expect(vrmSame('start', '09:05', '0905')).toBe(true);
    expect(vrmSame('cooldown', '', '0')).toBe(false);
  });
  it('(Codex card review 2) a tiny server number in e-notation reads back as valid', () => {
    expect(vrmInput('gapMin', '1e-7')).toBe(1e-7);
    expect(vrmInput('gapMin', '1e-7x')).toBeNull();
  });
});
