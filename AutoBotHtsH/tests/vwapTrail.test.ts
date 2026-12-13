import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { parseVwapTrail, vwapTrailStatus } from '../src/shared/vwapTrail';
import { VwapTrailDetails } from '../src/renderer/src/components/VwapTrailPanel';

const code = '005930';
const entry = { event: 'ENTRY', code, ts: '2026-12-11T09:30:00', entry: 10000, session: 'regular' };
const check = { event: 'VWAP_OBV_CHECK', code, entry_ts: entry.ts, bar: '2026-12-11T09:35:00',
  ready: true, peak: 10250, activated_at: '2026-12-11T09:34:00',
  ma5_ok: true, prev_close: 10240, prev_ma5: 10220, close: 10210, ma5: 10230,
  macd_ok: true, hist: [5, 4, 3], obv_ok: true, obv: 90, obv_low: 100 };
const read = (...rows: object[]) => parseVwapTrail(rows.map((r) => JSON.stringify(r)).join('\n'), code);

describe('rebound VWAP trailing details', () => {
  it('renders the existing runner checks and separates the signal from the fill', () => {
    const position = read(entry, { ...check, signal_at: '2026-12-11T09:35:02' },
      { event: 'EXIT', code, ts: '2026-12-11T09:35:03', exit: 10200, reason: 'trail' });
    const html = renderToStaticMarkup(createElement(VwapTrailDetails, { result: { ok: true, position } }));
    for (const value of ['트레일링 청산 판단', '청산 완료', '3/3', '09:35:02', '09:35:03', '10,200', '5 → 4 → 3', '현재 90 · 직전 5봉 최저 100'])
      expect(html).toContain(value);
    // [2026-12-14] (user) the 최종 판단 label is not in the 14px ✓ column (it wrapped one letter per line)
    expect(html).toContain('<li class="final"><span class="final-label">최종 판단</span>');
    expect(html).not.toContain('<b>최종 판단</b>');
  });

  it('distinguishes absent data, pre-activation, active and confirmed states', () => {
    expect(vwapTrailStatus(read())).toBe('데이터 부족');
    expect(vwapTrailStatus(read(entry))).toBe('데이터 부족');
    expect(vwapTrailStatus(read(entry, { ...check, ready: false }))).toBe('데이터 부족');
    expect(vwapTrailStatus(read(entry, { ...check, peak: 10199, activated_at: null }))).toBe('대기');
    expect(vwapTrailStatus(read(entry, { ...check, obv_ok: false }))).toBe('활성');
    expect(vwapTrailStatus(read(entry, { ...check, signal_at: '2026-12-11T09:35:02' }))).toBe('청산 신호 확정');
  });

  it('keeps a legacy close and ignores NXT checks and snapshots for a prior entry', () => {
    const old = read(entry, { ...check, obv_ok: false }, { event: 'EXIT', code, ts: '2026-12-11T09:34:30', exit: 10300, reason: 'tp' });
    expect(old?.exit?.reason).toBe('tp');
    expect(old?.check?.signalAt).toBeUndefined();
    expect(vwapTrailStatus(read({ ...entry, nxt: true }, check))).toBe('적용 대상 아님');
    expect(vwapTrailStatus(read({ ...entry, session: 'nxt_after' }, check))).toBe('적용 대상 아님');
    expect(read(entry, { ...entry, ts: '2026-12-11T10:30:00' }, check)?.check).toBeUndefined();
    expect(parseVwapTrail('null\n{corrupt', code)).toBeNull();
  });
});
