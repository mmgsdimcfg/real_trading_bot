/*
 * Update log
 * - [2026-11-30] type=test - unknown-list leftovers of 2026-11-30 mapped: [BOT FILLS] / [ORDER HOLD] / [SELL PENDING] -> ORDER row
 */
import { describe, expect, it } from 'vitest';
import { classify } from '../../src/bot/shared/mapping';
import { reasonKo } from '../../src/bot/shared/reasonKo';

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

describe('[2026-12-02] sell reprice / cancel lines (unknown list of 2026-12-02)', () => {
  it('reprice steps are info on the sell ORDER row', () => {
    expect(evOf('SEL RP CNCL', 'attempt=1/5 | requested=20,300 | 취소 요청 완료, 확인되는 대로 bid 재주문')).toMatchObject({ side: 'sell', condKey: 'ORDER', sub: 'SEL RP CNCL', result: 'info' });
    expect(evOf('SEL RP RSUB', 'attempt=1/5 | mode=bid | exch=NXT | price=20,250 | qty=24 | order_no=0001796500')).toMatchObject({ side: 'sell', condKey: 'ORDER', result: 'info' });
    expect(evOf('SEL RP SKIP', '매수1호가 조회 실패 - 다음 폴링에서 재시도')).toMatchObject({ side: 'sell', result: 'info' });
    expect(evOf('TRADE', 'SELL REPRICE RESUBMIT | qty=24 | mode=bid | exch=NXT | price=20,250 | order_no=0001796500')).toMatchObject({ side: 'sell', condKey: 'ORDER', sub: 'SELL REPRICE RESUBMIT', result: 'info' });
    expect(evOf('TRADE', 'SELL REPRICE CANCEL | qty=24')).toMatchObject({ side: 'sell', sub: 'SELL REPRICE CANCEL' });
  });
  it('failed steps are fail; the stale price guard holds sell _001', () => {
    for (const t of ['SEL RP ABORT', 'SEL CXL ERR', 'SEL CXL REJ', 'SEL RSUB REJ', 'SELL ERROR', 'SELL NOFILL']) {
      expect(evOf(t, '무엇인가 오류')).toMatchObject({ side: 'sell', condKey: 'ORDER', result: 'fail' });
    }
    expect(evOf('SELL REJECT', 'STALE_LIVE_PRICE | age=40s')).toMatchObject({ side: 'sell', condKey: '_001', result: 'hold' });
  });
});

// [2026-12-29] (user) the leftovers of 2026-12-29's 알 수 없는 태그 list
describe('[2026-12-29] HANDOVER / EXPOSURE / RULE BUY OFF', () => {
  it('are on the ORDER row', () => {
    expect(evOf('HANDOVER', '봇 보유 종목에 직접 추가매수 체결 (order 20261229:5786600) -> 봇 몫 14주를 직접 관리로 넘김 (봇은 이 종목을 팔지 않음: 손절·익절·당일 청산 없음, 오늘 다시 사지 않음)')).toMatchObject({ side: 'buy', condKey: 'ORDER', sub: 'HANDOVER', result: 'info' });
    expect(evOf('HANDOVER', '미체결 봇 주문 취소 오류: timeout').result).toBe('fail');
    expect(evOf('EXPOSURE', '계좌 0주 2회 연속 (봇 청산 경로 밖 매도) - 열린 주문 없음, 보유 수에서 뺌')).toMatchObject({ side: 'sell', condKey: 'ORDER', result: 'info' });
    const r = evOf('RULE BUY OFF', 'would BUY qty=45 price=15,410 session=regular | reason=TRIPLE_CROSS_1MIN_MA5_ABOVE_MA20+HYBRID_3MIN_CTX_SCORE_12');
    expect(r).toMatchObject({ side: 'buy', condKey: 'ORDER', result: 'info' });
    expect(reasonKo(r.reason)).toBe('규칙 매매 꺼짐 - 매수 조건은 통과했지만 주문하지 않음 (45주, 15,410원)');
  });
});
