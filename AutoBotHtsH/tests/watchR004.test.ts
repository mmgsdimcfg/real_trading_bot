// [2026-11-23] bot r004 -> watchlist tab of the trading day it is for, at the front
import { describe, expect, it } from 'vitest';
import { mergePicks, r004Entry, r004Src, renamePickTabs, selectionEntries } from '../src/shared/watchPicks';

const doc = (header: string[], codes: string[], mtime = '2026-11-23T16:22:22') => ({ mtime, header, codes: codes.map((code) => ({ code })) });
const H = ['# scan_date=20261123', '# for_trading_day=20261124 (r014 next trading day)', '# [r016] applied from picks by autoboth@x at 2026-11-23T16:22:22'];
let n = 0;
const id = () => `g${++n}`;

describe('r004 watchlist tab', () => {
  it('reads the trading day from the header', () => {
    const e = r004Entry(doc(H, ['192820', '008930']));
    expect(e).toMatchObject({ file: r004Src('20261124'), date: '20261124', codes: ['192820', '008930'] });
    expect(r004Entry(doc(['# hand made'], ['005930']))).toBeNull();
    expect(r004Entry(doc(H, []))).toBeNull();
    expect(r004Entry(null)).toBeNull();
  });
  it('adds the tab MMDD first, refreshes it when r004 changes, keeps a deleted tab away until then', () => {
    const g0 = [{ id: 'g1', name: '관심 1', codes: ['005930'] }];
    const a = mergePicks(g0, {}, [r004Entry(doc(H, ['192820', '008930']))!], id, 60, true);
    expect(a.groups.map((g) => g.name)).toEqual(['11/24', '관심 1']);
    expect(a.added).toEqual(['11/24']);
    // same r004 again: nothing to do
    expect(mergePicks(a.groups, a.imported, [r004Entry(doc(H, ['192820', '008930']))!], id, 60, true).changed).toBe(false);
    // r004 written again (new mtime): the same tab is refreshed in place
    const b = mergePicks(a.groups, a.imported, [r004Entry(doc(H, ['281820'], '2026-11-23T20:10:00'))!], id, 60, true);
    expect(b.groups.map((g) => [g.name, g.codes.join()])).toEqual([['11/24', '281820'], ['관심 1', '005930']]);
    // deleted by the user: not made again for the same r004
    const c = mergePicks(b.groups.slice(1), b.imported, [r004Entry(doc(H, ['281820'], '2026-11-23T20:10:00'))!], id, 60, true);
    expect(c.groups.map((g) => g.name)).toEqual(['관심 1']);
    // the next day's selection: a new tab first
    const H2 = ['# scan_date=20261124', '# for_trading_day=20261125 (r014 next trading day)'];
    const d = mergePicks(b.groups, b.imported, [r004Entry(doc(H2, ['005930'], '2026-11-24T20:10:00'))!], id, 60, true);
    expect(d.groups.map((g) => g.name)).toEqual(['11/25', '11/24', '관심 1']);
  });
  it('old MMDD tabs from picks / r004 get the MM/DD name, user tabs keep theirs', () => {
    const g = [
      { id: 'a', name: '1124', codes: ['1'], src: 'r004:20261124' },
      { id: 'b', name: '1120', codes: ['2'], src: '_20261120_picks.txt' },
      { id: 'c', name: '1234', codes: ['3'] },
      { id: 'd', name: '11/19', codes: ['4'], src: '_20261119_picks.txt' },
    ];
    const r = renamePickTabs(g);
    expect(r.changed).toBe(true);
    expect(r.groups.map((x) => x.name)).toEqual(['11/24', '11/20', '1234', '11/19']);
    expect(renamePickTabs(r.groups).changed).toBe(false);
  });
});

describe('[2026-11-30] the scan selection tabs', () => {
  const sel = (m = '2026-11-30T20:30:00') => ({
    scan_date: '20261130',
    mtime: m,
    select: [{ code: '000010' }, { code: '000020' }],
    vwap: [{ code: '000110' }],
    edge: [{ code: '000210' }, { code: '000220' }],
  });
  const H3 = ['# scan_date=20261130', '# for_trading_day=20261201 (r014 next trading day)'];
  it('the date tab shows the picks, not r004 (the union of the three methods)', () => {
    const e = r004Entry({ ...doc(H3, ['000010', '000110', '000210']), selection: sel() });
    expect(e?.codes).toEqual(['000010', '000020']);
    expect(r004Entry({ ...doc(H3, ['000010']), selection: { ...sel(), select: null } })?.codes).toEqual(['000010']);
  });
  it('date tab, Select, EdgeAI, VWAP at the front; replaced in place by the next scan', () => {
    const d = { ...doc(H3, ['000010', '000110', '000210']), selection: sel() };
    const g0 = [{ id: 'u', name: '관심 1', codes: ['005930'] }];
    const a = mergePicks(g0, {}, [...selectionEntries(d.selection).reverse(), r004Entry(d)!], id, 60, true);
    expect(a.groups.map((g) => [g.name, g.codes.join()])).toEqual([
      ['12/01', '000010,000020'],
      ['Select', '000010,000020'],
      ['EdgeAI', '000210,000220'],
      ['VWAP', '000110'],
      ['관심 1', '005930'],
    ]);
    const H4 = ['# scan_date=20261201', '# for_trading_day=20261202 (r014 next trading day)'];
    const s2 = { ...sel('2026-12-01T20:30:00'), scan_date: '20261201', vwap: [{ code: '000999' }] };
    const d2 = { ...doc(H4, ['000010'], '2026-12-01T20:31:00'), selection: s2 };
    const b = mergePicks(a.groups, a.imported, [...selectionEntries(s2).reverse(), r004Entry(d2)!], id, 60, true);
    expect(b.groups.map((g) => g.name)).toEqual(['12/02', '12/01', 'Select', 'EdgeAI', 'VWAP', '관심 1']);
    expect(b.groups.find((g) => g.name === 'VWAP')!.codes).toEqual(['000999']);
    expect(selectionEntries(null)).toEqual([]);
  });
});