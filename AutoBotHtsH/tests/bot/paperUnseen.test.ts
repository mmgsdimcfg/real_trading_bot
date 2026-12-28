/*
 * Update log
 * - [2026-12-28] type=test - 가상 매매 대상: the targets the runner does not look at now are listed with the reason; no_tick:* stage text
 */
import { describe, expect, it } from 'vitest';
import { paperStageText, unseenTargets } from '../../src/bot/shared/paper';

const at = (hm: string) => Date.parse(`2026-12-28T${hm}:00+09:00`);

describe('paper targets not judged now', () => {
  const syms = [
    { code: '000650', name: '천일고속', nxt: false },
    { code: '356860', name: '티엘비', nxt: true, holdSkipped: true },
    { code: '066570', name: 'LG전자', nxt: true },
  ];
  it('gives the reason in the after-market', () => {
    expect(unseenTargets(['000650', '356860', '066570', '003550'], ['003550'], syms, at('16:27'))).toEqual([
      { code: '000650', name: '천일고속', why: 'NXT 거래 종목 아님 - 정규장에만 판정' },
      { code: '356860', name: '티엘비', why: '계좌 보유 종목 - 가상 매매 판정 안 함' },
      { code: '066570', name: 'LG전자', why: '최근 10분 판정 기록 없음' },
    ]);
  });
  it('does not blame NXT in the regular session or for a symbol the log does not name', () => {
    expect(unseenTargets(['000650'], [], syms, at('10:00'))[0].why).toBe('최근 10분 판정 기록 없음');
    expect(unseenTargets(['111111'], [], syms, at('16:27'))[0].why).toBe('최근 10분 판정 기록 없음');
  });
  it('reads the 60-tick data stages', () => {
    expect(paperStageText('no_tick:no_nxt_tick')).toContain('NXT 60틱봉 없음');
    expect(paperStageText('no_tick:nxt_bar_stale_1713s')).toContain('마지막 봉 28분 전');
    expect(paperStageText('no_tick:bar_stale_45s')).toContain('45초');
    expect(paperStageText('no_tick:invalid_bar')).toBe('60틱봉 무효 (체결 누락)');
    expect(paperStageText('below_threshold')).toBe('확률 미달');
    expect(paperStageText(undefined)).toBe('-');
  });
});
