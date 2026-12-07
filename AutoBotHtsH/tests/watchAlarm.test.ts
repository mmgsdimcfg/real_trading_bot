// [2026-12-07] (user 2026-12-07) the ALARM tab holds today's rebound alert symbols
import { describe, expect, it } from 'vitest';
import { ALARM_SRC, syncAlarmTab } from '../src/shared/watchPicks';

const id = () => 'new';
describe('syncAlarmTab', () => {
  it('takes over the user tab named ALARM and fills it', () => {
    const g = [{ id: 'a', name: '관심 1', codes: ['1'] }, { id: 'b', name: 'ALARM', codes: [] }];
    const r = syncAlarmTab(g, ['207940', '081660'], id, 60);
    expect(r.changed).toBe(true);
    expect(r.groups[1]).toEqual({ id: 'b', name: 'ALARM', codes: ['207940', '081660'], src: ALARM_SRC });
    expect(r.groups[0]).toBe(g[0]);
  });
  it('no change when the codes are the same; a new day empties it', () => {
    const g = [{ id: 'b', name: 'ALARM', codes: ['1'], src: ALARM_SRC }];
    expect(syncAlarmTab(g, ['1'], id, 60).changed).toBe(false);
    expect(syncAlarmTab(g, [], id, 60).groups[0].codes).toEqual([]);
  });
  it('makes the tab only when there are alerts, and keeps it when renamed', () => {
    expect(syncAlarmTab([{ id: 'a', name: 'x', codes: [] }], [], id, 60).changed).toBe(false);
    const r = syncAlarmTab([{ id: 'a', name: 'x', codes: [] }], ['1'], id, 60);
    expect(r.groups[1]).toEqual({ id: 'new', name: 'ALARM', codes: ['1'], src: ALARM_SRC });
    const renamed = [{ id: 'b', name: '알림', codes: [], src: ALARM_SRC }, { id: 'c', name: 'ALARM', codes: ['9'] }];
    const r2 = syncAlarmTab(renamed, ['2'], id, 60);
    expect(r2.groups[0].codes).toEqual(['2']);
    expect(r2.groups[1].codes).toEqual(['9']);
  });
});
