// [2026-12-20] VWAP 회복 모멘텀 (server r038, paper only) on the timeline: the failed condition names / values of a trace row, its
// stage rows, and that it never becomes a real holder or a real trade's method
import { describe, expect, it } from 'vitest';
import { evalRowFields, evalRowKo, paperTradesAsTrades, parseStrategyEvalRows, vrmFields } from '../../src/bot/shared/sideTimeline';
import { STAGE_ROWS, stageRowOf, STRATEGY_TAGS } from '../../src/bot/shared/strategyEvents';
import { sellHolder } from '../../src/bot/shared/sellHolder';

const row = JSON.stringify({
  t: '2026-12-18T11:28:03', bar: '11:28', code: '006340', mode: 'paper', stage: 'vrm_fail', failed: 'rsi_min,macd',
  failed_ko: 'RSI 하한, MACD > 0', ma5: 11032, ma20: 11022, ma60: 10999, span_a: 10985, span_b: 10965, rsi: 50.1, rsi_sig: 49,
  macd: -1.5, hist: 0.3, di_up: true, ma5_over_20: true, adx: 30.2, vol_ratio: 1.8, turnover: 5.2e9, price: 11050,
});

describe('VWAP 회복 모멘텀 trace rows', () => {
  it('shows the failed condition names first, then the values', () => {
    const [r] = parseStrategyEvalRows(row + '\n');
    const f = evalRowFields(r);
    expect(f.stage).toBe('필수 조건 미충족');
    expect(f.rows[0]).toEqual(['실패 조건', 'RSI 하한, MACD > 0']);
    expect(Object.fromEntries(f.rows)['RSI / 시그널']).toBe('50.10 / 49.00');
    expect(evalRowKo(r)).toContain('실패: RSI 하한, MACD > 0');
    expect(stageRowOf('vrm', r)).toBe('cond');
  });
  it('shows the values of a bar that passed (no failed_ko in the trace row)', () => {
    const f = vrmFields({ cond_ok: true, ma5: 100, ma20: 99, ma60: 98, rsi: 60, rsi_sig: 55, gap_live: 0.4 });
    expect(f[0]).toEqual(['필수 조건', '모두 충족']);
    expect(Object.fromEntries(f)['RSI / 시그널']).toBe('60.00 / 55.00');
    expect(stageRowOf('vrm', { stage: 'no_prev' })).toBe('turn');
    expect(stageRowOf('vrm', { stage: 'late' })).toBe('recheck');
  });
  it('a paper buy (bought) is shown as a success', () => {
    const [r] = parseStrategyEvalRows(JSON.stringify({ t: '2026-12-18T10:00:03', bar: '10:00', code: '006340', mode: 'paper', stage: 'bought', cond_ok: true }) + '\n');
    expect(evalRowFields(r).ok).toBe(true);
  });
  it('adds nothing to the rows of the other methods', () => {
    expect(vrmFields({ vwap: 100, gap: 0.5 })).toEqual([]);
  });
  it('has its own stage rows and log tag', () => {
    expect(STAGE_ROWS.vrm.map((x) => x.key)).toEqual(expect.arrayContaining(['cond', 'turn', 'reentry', 'recheck', 'signal', 'order']));
    expect(stageRowOf('vrm', { stage: 'no_transition' })).toBe('turn');
    expect(stageRowOf('vrm', { stage: 'gap_recheck' })).toBe('recheck');
    expect(stageRowOf('vrm', { stage: 'no_data' })).toBe('data');
    expect(STRATEGY_TAGS['VRM PAPER']).toEqual({ strategy: 'vrm', mode: 'paper' });
    expect(STRATEGY_TAGS['VRM LIVE']).toEqual({ strategy: 'vrm', mode: 'live' });
  });
  it('(Codex VRM live review 13) a [VRM LIVE] line is a live VRM event of the symbol, a [VRM PAPER] line a paper one', async () => {
    const { DayEngine } = await import('../../src/bot/shared/engine');
    const e = new DayEngine('20261218', { buy: [], sell: [] } as never);
    e.feedMainLines([
      '2026-12-18 10:00:02,000 [INFO]   [VRM LIVE    ] 005930_삼성전자 | 신호 10:00 - 실전 주문으로 넘김 | VRM_x',
      '2026-12-18 10:05:02,000 [INFO]   [VRM PAPER   ] 000660_SK하이닉스 | 신호 10:05 - 매수 안 함 (limit)',
    ]);
    const side = (code: string) => ((e as unknown as { syms: Map<string, { side: { strategy: string; mode: string }[] }> }).syms.get(code)?.side || [])
      .map((x) => `${x.strategy}/${x.mode}`);
    expect(side('005930')).toEqual(['vrm/live']);
    expect(side('000660')).toEqual(['vrm/paper']);
  });
  it('paper markers carry no trade method, and it is never the real holder', () => {
    const t = paperTradesAsTrades([{ code: '006340', name: 'x', entryTs: 1, entry: 100, exitTs: 2, exit: 101, reason: 'tp' } as never], '006340', 'vrm');
    expect(t.map((x) => x.strategy)).toEqual([undefined, undefined]);
    const h = sellHolder(false, [], [{ id: 1, ts: 1, code: '006340', strategy: 'vrm', mode: 'paper', kind: 'paper_buy', text: '', raw: '' }]);
    expect(h).toEqual({ real: null, paper: ['vrm'] });
  });
});
