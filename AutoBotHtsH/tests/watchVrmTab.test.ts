// [2026-12-21] (user: "VRM 탭 고정") the fixed VRM watchlist tab = the bot's VWAP 회복 모멘텀 target list
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { selectionEdits, selectionEntries, syncVrmTab, VRM_SRC, VRM_TAB } from '../src/shared/watchPicks';

type G = { id: string; name: string; codes: string[]; src?: string };
let n = 0;
const id = () => `v${++n}`;
const L = (...codes: string[]) => codes.map((code) => ({ code }));

describe('VRM tab', () => {
  it('is made even for an empty list, after SWING / VWAP / the date tab', () => {
    const groups = [
      { id: 'd', name: '12/22', codes: ['1'], src: 'r004:20261222' },
      { id: 's', name: 'Select', codes: [], src: 'sel:Select' },
      { id: 'w', name: 'VWAP', codes: [], src: 'sel:VWAP' },
      { id: 'u', name: 'mine', codes: ['9'] },
    ];
    const r = syncVrmTab(groups, {}, [], id, 60);
    expect(r.changed).toBe(true);
    expect(r.groups.map((g) => g.name)).toEqual(['12/22', 'Select', 'VWAP', VRM_TAB, 'mine']);
    expect(r.groups[3]).toMatchObject({ codes: [], src: VRM_SRC });
    // nothing new: no change
    expect(syncVrmTab(r.groups, r.imported, [], id, 60).changed).toBe(false);
    // no tab to follow: last
    expect(syncVrmTab([{ id: 'u', name: 'mine', codes: [] }], {}, L('5'), id, 60).groups.map((g) => g.name)).toEqual(['mine', VRM_TAB]);
  });

  it('follows the bot list when it changes, and comes back when deleted', () => {
    const r = syncVrmTab<G>([], {}, L('000660'), id, 60);
    const edited = r.groups.map((g) => ({ ...g, codes: [...g.codes, '005930'] }));
    // a tab edit the bot has not stored (yet): kept while the bot's list is the same
    expect(syncVrmTab(edited, r.imported, L('000660'), id, 60).changed).toBe(false);
    // the bot's list changed: the tab takes it
    const r2 = syncVrmTab(edited, r.imported, L('000660', '005930', '035420'), id, 60);
    expect(r2.groups[0].codes).toEqual(['000660', '005930', '035420']);
    // deleted by the user: made again (a fixed tab)
    const r3 = syncVrmTab<G>([], r2.imported, L('000660', '005930', '035420'), id, 60);
    expect(r3.groups.map((g) => [g.name, g.codes.length])).toEqual([[VRM_TAB, 3]]);
    // cap
    expect(syncVrmTab<G>([], {}, L('1', '2', '3'), id, 2).groups[0].codes).toEqual(['1', '2']);
  });

  it('an older server (no vrm key) changes nothing', () => {
    const g = [{ id: 'u', name: 'mine', codes: [] }];
    expect(syncVrmTab(g, {}, undefined, id, 60)).toEqual({ groups: g, imported: {}, changed: false });
  });

  it('edits of the VRM tab are VRM edits', () => {
    const prev = [{ id: 'a', name: VRM_TAB, codes: ['1', '2'], src: VRM_SRC }];
    const next = [{ id: 'a', name: VRM_TAB, codes: ['2', '3'], src: VRM_SRC }];
    expect(selectionEdits(prev, next)).toEqual([{ method: 'vrm', id: 'a', tab: VRM_TAB, add: ['3'], remove: ['1'] }]);
  });

  it('the store saves VRM removals as an always-exclude (the list follows VWAP) and undoes a cancelled VRM edit', () => {
    const src = readFileSync('src/renderer/src/store.ts', 'utf8');
    expect(src).toMatch(/if \(e\.remove\.length\) patch\.exclude_add = \{ \[e\.method\]: e\.remove \};/);
    expect(src).not.toMatch(/include_remove/);
    expect(src).toMatch(/return vrmEdits;/);
    expect(src).toMatch(/syncVrmTab\(r\.groups, r\.imported, res\.data\?\.selection\?\.vrm/);
  });
});

// [2026-12-21] (user: 각 매매 방식의 대상 종목은 관심종목의 각 탭에) the stored target lists fill the Select / EdgeAI / VWAP tabs
describe('method target tabs', () => {
  const base = { scan_date: '20261218', select: L('1', '2'), vwap: L('3'), edge: L('4'), mtime: '2026-12-18T16:00:00' };
  it('a stored list wins and is versioned by its codes; a method without one keeps the selection list', () => {
    const e = selectionEntries({ ...base, targets: { select: L('2', '9'), vwap: L('3', '5', '6') } });
    const by = Object.fromEntries(e.map((x) => [x.name, x]));
    expect(by.Select).toMatchObject({ codes: ['2', '9'], byCodes: true });
    expect(by.VWAP).toMatchObject({ codes: ['3', '5', '6'], byCodes: true });
    expect(by.EdgeAI.codes).toEqual(['4']);
    expect(by.EdgeAI.byCodes).toBeUndefined();
  });
  it('shows the stored lists even without a selection of the scan', () => {
    const e = selectionEntries({ scan_date: null, select: null, vwap: null, edge: null, mtime: null, targets: { edge: L('7') } });
    expect(e.map((x) => [x.name, x.codes])).toEqual([['EdgeAI', ['7']]]);
  });
});
