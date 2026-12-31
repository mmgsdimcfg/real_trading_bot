// [2026-12-31] (user: 매매 방식 현황에서 각 방식이 눌리지 않음) every method can be opened, and Edge AI shows both paper books
import { describe, expect, it } from 'vitest';
import { unitInfos, viewUnitOf, type UnitInfo } from '../../src/bot/shared/methodUnits';
import { mergeEdgeStatus, mergeEdgeTrades, type PaperStatus, type PaperTrade } from '../../src/bot/shared/paper';

const none = { live: 0, paper: 0 };
const o = (x: object = {}) => ({ picked: null, liveNow: false, ruleUnit: 'rule_ext' as const, records: none, ...x });
const u = (key: string, method: string, x: object = {}) => ({ key, method, mode: key.endsWith('live') ? 'live' : 'paper', entryRunning: false, switchOn: false, ...x }) as unknown as UnitInfo;

describe('the tile a method opens with', () => {
  it('works with the bot off: the day\'s records, then the switch, then the fixed path', () => {
    const units = [u('vwap_paper', 'vwap'), u('vwap_live', 'vwap', { switchOn: true }), u('edge_paper', 'edge'), u('edge_live', 'edge')];
    expect(viewUnitOf('vwap', units, o({ records: { live: 0, paper: 3 } }))).toBe('vwap_paper');
    expect(viewUnitOf('vwap', units, o())).toBe('vwap_live');
    expect(viewUnitOf('edge', units, o())).toBe('edge_paper');
    expect(viewUnitOf('rule', units, o())).toBe('rule_ext');
    expect(viewUnitOf('edge', [], o())).toBe('edge_paper');
  });
  it('the running one first on the live day; a picked tile stays', () => {
    const units = [u('vwap_paper', 'vwap', { entryRunning: true }), u('vwap_live', 'vwap')];
    expect(viewUnitOf('vwap', units, o({ liveNow: true, records: { live: 2, paper: 0 } }))).toBe('vwap_paper');
    expect(viewUnitOf('vwap', units, o({ picked: 'vwap_live', liveNow: true }))).toBe('vwap_live');
    expect(viewUnitOf('edge', units, o({ picked: 'vwap_live' }))).toBe('edge_paper');
  });
  it('real unit infos of a stopped bot are not empty', () => expect(unitInfos({} as never, false).length).toBe(8));
});

describe('both Edge AI paper books', () => {
  it('one list in entry order, each trade marked', () => {
    const t = (code: string, entryTs: number) => ({ code, entryTs }) as PaperTrade;
    expect(mergeEdgeTrades([t('A', 5)], [t('B', 3), t('C', 9)]).map((x) => [x.code, x.basis])).toEqual([['B', '1m'], ['A', '60t'], ['C', '1m']]);
  });
  it('a symbol held in one book is held', () => {
    const st = (asof: number, symbols: object[]) => ({ asof, symbols }) as unknown as PaperStatus;
    const m = mergeEdgeStatus(st(10, [{ code: 'A', at: 1, position: { entry: 5 } }, { code: 'B', at: 9 }]), st(20, [{ code: 'A', at: 8 }, { code: 'B', at: 2 }, { code: 'C', at: 3 }]));
    expect(m!.symbols.map((s) => [s.code, s.at])).toEqual([['A', 1], ['B', 9], ['C', 3]]);
    expect(mergeEdgeStatus(null, st(1, []))!.asof).toBe(1);
  });
});
