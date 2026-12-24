// [2026-11-23] bot r004 -> watchlist tab of the trading day it is for, at the front
import { describe, expect, it } from 'vitest';
import { legacySwingHash, mergePicks, r004Entry, r004Src, renamePickTabs, selectionEdits, selectionEntries, undoSelectionEdits } from '../src/shared/watchPicks';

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
  it('(Codex 42nd re-review) a new SWING tab goes after VWAP (else after the date tab); r004 without a scan date gives the swing list only', () => {
    const d = { ...doc(H3, ['000010']), selection: sel() };
    const a = mergePicks([{ id: 'u', name: '관심 1', codes: [] }], {}, [...selectionEntries(d.selection).reverse(), r004Entry(d)!], id, 60, true);
    expect(a.groups.map((g) => g.name)).toEqual(['12/01', 'Select', 'EdgeAI', 'VWAP', '관심 1']);
    // the server starts sending swing later: the tab joins after VWAP, the date tab stays first
    const s = { ...sel(), swing: [{ code: '000501' }] };
    const b = mergePicks(a.groups, a.imported, [...selectionEntries(s).reverse(), r004Entry({ ...d, selection: s })!], id, 60, true);
    expect(b.groups.map((g) => g.name)).toEqual(['12/01', 'Select', 'EdgeAI', 'VWAP', 'SWING', '관심 1']);
    // only a date tab: after it
    const c = mergePicks([{ id: 'd', name: '12/01', codes: ['1'], src: 'r004:20261201' }, { id: 'u', name: '관심 1', codes: [] }], {},
      selectionEntries({ ...s, select: null }), id, 60, true);
    expect(c.groups.map((g) => g.name)).toEqual(['12/01', 'SWING', '관심 1']);
    // no scan date (r004 without a header): only SWING, no Select / EdgeAI / VWAP tab
    const n0 = selectionEntries({ scan_date: null, select: null, vwap: null, edge: null, swing: [{ code: '000501' }], mtime: null });
    expect(n0.map((e) => e.name)).toEqual(['SWING']);
    expect(mergePicks([], {}, n0, id, 60, true).groups.map((g) => [g.name, g.codes.join()])).toEqual([['SWING', '000501']]);
    // (Codex 43rd re-review) the last swing file left (no scan date): swing null empties the tab
    const n1 = selectionEntries({ scan_date: null, select: null, vwap: null, edge: null, swing: null, mtime: null });
    const m0 = mergePicks([], {}, n0, id, 60, true);
    const m1 = mergePicks(m0.groups, m0.imported, n1, id, 60, true);
    expect(m1.groups.find((g) => g.name === 'SWING')!.codes).toEqual([]);
    // (Codex 44th re-review) the same null again: nothing to do; no swing key (could not be read): the tab is left as it is
    expect(mergePicks(m1.groups, m1.imported, n1, id, 60, true).changed).toBe(false);
    expect(selectionEntries({ scan_date: null, select: null, vwap: null, edge: null, mtime: null })).toEqual([]);
    // (Codex 45th re-review) a scan response whose swing could not be read (no key, same mtime): the edited Select tab and the SWING
    // tab stay as they are, the stored versions too
    const full = { ...sel(), swing: [{ code: '000501' }] };
    const f0 = mergePicks([], {}, selectionEntries(full).reverse(), id, 60, true);
    const f1 = f0.groups.map((g) => (g.name === 'Select' ? { ...g, codes: [...g.codes, '000999'] } : g));
    const { swing: _drop, ...noSwing } = full;
    const f2 = mergePicks(f1, f0.imported, selectionEntries(noSwing).reverse(), id, 60, true);
    expect(f2.changed).toBe(false);
    expect(f2.groups).toBe(f1);
  });
  it('(Codex 43rd re-review) SWING is placed after the tabs made in the same call; an older numeric version is converted without touching the tab', () => {
    // only Select exists; VWAP and SWING arrive together: SWING right after the new VWAP
    const s = { scan_date: '20261130', mtime: '2026-11-30T20:30:00', select: [{ code: '1' }], edge: [], vwap: [{ code: '2' }], swing: [{ code: '000501' }] };
    const g0 = [{ id: 's', name: 'Select', codes: ['1'], src: 'sel:Select' }];
    const imp0 = { 'sel:Select': Date.parse(s.mtime) };
    const r = mergePicks(g0, imp0, selectionEntries(s).reverse(), id, 60, true);
    const names = r.groups.map((g) => g.name);
    expect(names[names.indexOf('VWAP') + 1]).toBe('SWING');
    // 1.1.69_004 stored the hash of the same list; the user had added a code: the edit stays, only the version changes
    const edited = [{ id: 'w', name: 'SWING', codes: ['000501', '000999'], src: 'sel:SWING' }];
    const sw = selectionEntries({ ...s, select: null }).filter((e) => e.name === 'SWING');
    const a = mergePicks(edited, { 'sel:SWING': legacySwingHash(['000501']) }, sw, id, 60, true);
    expect(a.groups).toEqual(edited);
    expect(a.imported['sel:SWING']).toBe('codes:000501');
    // deleted by the user under the old version: not made again
    expect(mergePicks([], { 'sel:SWING': legacySwingHash(['000501']) }, sw, id, 60, true).groups).toEqual([]);
    // an older build's selection mtime with the tab already holding the list: converted, nothing else
    const same = [{ id: 'w', name: 'SWING', codes: ['000501'], src: 'sel:SWING' }];
    expect(mergePicks(same, { 'sel:SWING': 1797190000000 }, sw, id, 60, true).groups).toEqual(same);
    // (Codex 44th re-review) the decided priority on a legacy hash collision: the tab is kept (until the list changes again)
    expect(legacySwingHash(['382895', '998530'])).toBe(legacySwingHash(['245975', '129098']));
    const col = [{ id: 'w', name: 'SWING', codes: ['382895', '998530'], src: 'sel:SWING' }];
    const swc = selectionEntries({ ...s, select: null, swing: [{ code: '245975' }, { code: '129098' }] });
    const k = mergePicks(col, { 'sel:SWING': legacySwingHash(['382895', '998530']) }, swc, id, 60, true);
    expect(k.groups).toEqual(col);
    const next = selectionEntries({ ...s, select: null, swing: [{ code: '000777' }, { code: '245975' }, { code: '129098' }] });
    expect(mergePicks(k.groups, k.imported, next, id, 60, true).groups[0].codes).toEqual(['000777', '245975', '129098']);
    // a different list under an old number: refreshed as before
    expect(mergePicks(edited, { 'sel:SWING': 1797190000000 }, sw, id, 60, true).groups[0].codes).toEqual(['000501']);
  });
  it('the date tab shows the picks, not r004 (the union of the three methods)', () => {
    const e = r004Entry({ ...doc(H3, ['000010', '000110', '000210']), selection: sel() });
    expect(e?.codes).toEqual(['000010', '000020']);
    expect(r004Entry({ ...doc(H3, ['000010']), selection: { ...sel(), select: null } })?.codes).toEqual(['000010']);
  });
  it('[2026-12-24] (user) an r004 of the unified composition (target_mode=unified): the date tab = r004 (the common 40)', () => {
    const e = r004Entry({ ...doc([...H3, '# target_mode=unified'], ['000010', '000020', '000210', '000220']), selection: sel() });
    expect(e?.codes).toEqual(['000010', '000020', '000210', '000220']);
    expect(e?.file).toBe(r004Src('20261201'));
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
    // [2026-12-01] a rescan without an EdgeAI list (model failed / made from older picks -> null): the EdgeAI tab is emptied, kept
    const s3 = { scan_date: '20261202', select: [{ code: '000777' }], vwap: [{ code: '000888' }], edge: null, mtime: '2026-12-02T21:00:00' };
    const c = mergePicks(b.groups, b.imported, selectionEntries(s3).reverse(), id, 60, true);
    expect(c.groups.find((g) => g.name === 'EdgeAI')!.codes).toEqual([]);
    expect(c.groups.find((g) => g.name === 'VWAP')!.codes).toEqual(['000888']);
    expect(selectionEntries({ ...s3, select: null })).toEqual([]);
  });
  it('[2026-12-14] SWING tab after VWAP: the server list as is, refreshed by the next scan, kept without a list, no method edits', () => {
    const d = { ...doc(H3, ['000010']), selection: { ...sel(), swing: [{ code: '000501' }, { code: '000502' }] } };
    const a = mergePicks([], {}, [...selectionEntries(d.selection).reverse(), r004Entry(d)!], id, 60, true);
    expect(a.groups.map((g) => g.name)).toEqual(['12/01', 'Select', 'EdgeAI', 'VWAP', 'SWING']);
    expect(a.groups.find((g) => g.name === 'SWING')!.codes).toEqual(['000501', '000502']);
    // next scan: the server's 20-day list (new pick first, an old one may have left)
    const s2 = { ...sel('2026-12-01T20:30:00'), scan_date: '20261201', swing: [{ code: '000503' }, { code: '000501' }] };
    const b = mergePicks(a.groups, a.imported, selectionEntries(s2).reverse(), id, 60, true);
    expect(b.groups.find((g) => g.name === 'SWING')!.codes).toEqual(['000503', '000501']);
    expect(b.groups.filter((g) => g.name === 'SWING').length).toBe(1);
    // an older server (no swing key): no SWING entry, the tab is left as it is
    expect(selectionEntries({ ...s2, swing: undefined }).some((e) => e.name === 'SWING')).toBe(false);
    // (Codex 41st re-review) the same selection mtime but an old pick left the 20-day window: the tab is refreshed
    const s3 = { ...s2, swing: [{ code: '000503' }] };
    const b2 = mergePicks(b.groups, b.imported, selectionEntries(s3).reverse(), id, 60, true);
    expect(b2.groups.find((g) => g.name === 'SWING')!.codes).toEqual(['000503']);
    // the same list again: nothing to do
    expect(mergePicks(b2.groups, b2.imported, selectionEntries(s3).reverse(), id, 60, true).changed).toBe(false);
    // every swing file left the window (null): the tab is emptied (kept)
    const b3 = mergePicks(b2.groups, b2.imported, selectionEntries({ ...s2, swing: null }).reverse(), id, 60, true);
    expect(b3.groups.find((g) => g.name === 'SWING')!.codes).toEqual([]);
    // the tab keeps the newest 60 (the watchlist group limit; the server list is newest first)
    const many = Array.from({ length: 70 }, (_, i) => ({ code: String(100000 + i) }));
    const b4 = mergePicks(b3.groups, b3.imported, selectionEntries({ ...s2, swing: many }).reverse(), id, 60, true);
    expect(b4.groups.find((g) => g.name === 'SWING')!.codes).toEqual(many.slice(0, 60).map((c) => c.code));
    // a swing list without the Select list is still shown
    expect(selectionEntries({ ...s2, select: null }).map((e) => e.name)).toEqual(['SWING']);
    // (Codex 42nd re-review) two lists of the same old hash version both refresh (the list itself is the version)
    const c1 = mergePicks(b4.groups, b4.imported, selectionEntries({ ...s2, swing: [{ code: '165391' }, { code: '435106' }] }), id, 60, true);
    const c2 = mergePicks(c1.groups, c1.imported, selectionEntries({ ...s2, swing: [{ code: '283251' }, { code: '856822' }] }), id, 60, true);
    expect(c2.groups.find((g) => g.name === 'SWING')!.codes).toEqual(['283251', '856822']);
    // the user editing the SWING tab is no method target edit
    const edited = b.groups.map((g) => (g.name === 'SWING' ? { ...g, codes: [...g.codes, '000999'] } : g));
    expect(selectionEdits(b.groups, edited)).toEqual([]);
  });
  it('[2026-12-01] a failed save undoes only that edit (a later edit of the same tab stays)', () => {
    const t = [{ id: 'a', codes: ['1', 'A', 'B'] }, { id: 'b', codes: ['9'] }];
    const u = undoSelectionEdits(t, [{ id: 'a', add: ['A'], remove: ['2'] }]);
    expect(u[0].codes).toEqual(['1', 'B', '2']);
    expect(u[1]).toBe(t[1]);
    expect(undoSelectionEdits(t, [{ id: 'a', add: ['Z'], remove: [] }])[0]).toBe(t[0]);
  });
});

describe('[2026-11-30] edits of the selection tabs -> always include / exclude', () => {
  const g = (id: string, name: string, codes: string[], src?: string) => ({ id, name, codes, src });
  it('adds and removes per tab, nothing for other tabs, reorders, renames or whole tabs', () => {
    const prev = [g('a', 'VWAP', ['1', '2'], 'sel:VWAP'), g('b', 'EdgeAI', ['5'], 'sel:EdgeAI'), g('c', '관심 1', ['9']), g('d', '12/01', ['1'], 'r004:20261201')];
    const next = [g('a', 'VWAP', ['2', '3'], 'sel:VWAP'), g('b', 'Edge', ['5'], 'sel:EdgeAI'), g('c', '관심 1', ['9', '8']), g('d', '12/01', ['1', '7'], 'r004:20261201')];
    expect(selectionEdits(prev, next)).toEqual([{ method: 'vwap', id: 'a', tab: 'VWAP', add: ['3'], remove: ['1'] }]);
    expect(selectionEdits(prev, [g('a', 'VWAP', ['2', '1'], 'sel:VWAP')])).toEqual([]);
    expect(selectionEdits([], [g('a', 'VWAP', ['1'], 'sel:VWAP')])).toEqual([]);
    expect(selectionEdits([g('s', 'Select', ['1'], 'sel:Select')], [g('s', 'Select', ['1', '4'], 'sel:Select')])).toEqual([{ method: 'rule', id: 's', tab: 'Select', add: ['4'], remove: [] }]);
  });
});