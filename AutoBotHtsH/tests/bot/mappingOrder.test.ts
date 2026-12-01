/*
 * Update log
 * - [2026-11-30] type=test - unknown-list leftovers of 2026-11-30 mapped: [BOT FILLS] / [ORDER HOLD] / [SELL PENDING] -> ORDER row
 */
import { describe, expect, it } from 'vitest';
import { classify } from '../../src/bot/shared/mapping';

const evOf = (tag: string, rest: string) => {
  const o = classify(tag, rest);
  if (o.kind !== 'event') throw new Error(`${tag} not mapped: ${o.kind}`);
  return o.ev;
};

describe('[2026-11-30] order bookkeeping tags', () => {
  it('BOT FILLS: the side of the fill, info on ORDER', () => {
    expect(evOf('BOT FILLS', '직접 매도 1주 (order 20261130:7456900) -> 봇 몫 0')).toMatchObject({ side: 'sell', condKey: 'ORDER', sub: 'BOT FILLS', result: 'info' });
    expect(evOf('BOT FILLS', '직접 매수 9주 (order 20261130:6759800) -> 봇 몫 0')).toMatchObject({ side: 'buy', result: 'info' });
    expect(evOf('BOT FILLS', 'buy 10주 체결 반영 (order 20261130:5380200) -> 봇 몫 10')).toMatchObject({ side: 'buy', result: 'info' });
    expect(evOf('BOT FILLS', 'sell 1주 체결 반영 (order 20261130:17591100) -> 봇 몫 0').side).toBe('sell');
  });
  it('ORDER HOLD: held = hold, released / nothing open = info, side=sell on the sell side', () => {
    expect(evOf('ORDER HOLD', '주문 응답 없음 - 접수됐을 수 있어 브로커 확인 전까지 이 종목 주문 보류')).toMatchObject({ side: 'buy', condKey: 'ORDER', sub: 'ORDER HOLD', result: 'hold' });
    expect(evOf('ORDER HOLD', 'side=sell - 브로커에 열린 주문 없음, 다음 계좌 동기화 뒤 보류 해제 (그 사이 체결은 계좌 동기화로 반영)')).toMatchObject({ side: 'sell', result: 'info' });
    expect(evOf('ORDER HOLD', 'side=sell - 브로커에 아직 열린 주문, 이 종목 주문 보류 유지')).toMatchObject({ side: 'sell', result: 'hold' });
    expect(evOf('ORDER HOLD', '보류 해제')).toMatchObject({ side: 'buy', result: 'info' });
  });
  it('SELL PENDING: an open sell', () => {
    expect(evOf('SELL PENDING', 'filled=0/1 | remaining=1 | current_qty=1')).toMatchObject({ side: 'sell', condKey: 'ORDER', sub: 'SELL PENDING', result: 'hold', reason: 'filled=0/1' });
  });
});

// [2026-12-01] (user 2026-12-01) the leftovers of 2026-12-01's 알 수 없는 태그 list
describe('[2026-12-01] SELL FAIL / other methods\' TARGET notes', () => {
  it('SELL FAIL: a failed sell order with the error and the exit reason', () => {
    expect(evOf('SELL FAIL', 'qty=12 | UNKNOWN_ORDER_ERROR | reason=VWAP_SL_1.27PCT')).toMatchObject({
      side: 'sell',
      condKey: 'ORDER',
      sub: 'SELL FAIL',
      result: 'fail',
      reason: 'UNKNOWN_ORDER_ERROR (VWAP_SL_1.27PCT)',
    });
  });
  it('TARGET: the VWAP / Edge AI note is ignored, the rule note stays on PREP', () => {
    expect(classify('TARGET', 'vwap 대상 종목 아님 - 신규 매수 평가 안 함').kind).toBe('ignore');
    expect(classify('TARGET', 'edge 대상 종목 아님 - 신규 매수 평가 안 함').kind).toBe('ignore');
    expect(evOf('TARGET', 'rule 대상 종목 아님 - 신규 매수 평가 안 함')).toMatchObject({ condKey: 'PREP', reason: 'NOT_RULE_TARGET' });
    expect(classify('TARGET', '무엇인가 새 문구').kind).toBe('unknown');
  });
});
