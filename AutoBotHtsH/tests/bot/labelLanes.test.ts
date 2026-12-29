/*
 * Update log
 * - [2026-11-30] type=test - label lanes of the timeline fill markers (no two labels overlap)
 */
import { describe, expect, it } from 'vitest';
import { layoutLanes, stackTags, textWidth } from '../../src/bot/shared/labelLanes';

const overlap = (a: { x0: number; x1: number; lane: number }, b: { x0: number; x1: number; lane: number }) => a.lane === b.lane && a.x0 < b.x1 && b.x0 < a.x1;

describe('[2026-11-30] layoutLanes', () => {
  it('text width: Hangul wider than digits', () => {
    expect(textWidth('매수')).toBe(22);
    expect(textWidth('12')).toBe(14);
  });
  it('near lines go to other lanes, far ones share lane 0, input order kept', () => {
    const items = [
      { x: 100, w: 120 },
      { x: 130, w: 90 },
      { x: 400, w: 60 },
      { x: 105, w: 50 },
    ];
    const out = layoutLanes(items, 0, 1000);
    expect(out.map((o) => o.lane)).toEqual([0, 2, 0, 1]); // placed left to right: x=105 before x=130
    for (let i = 0; i < out.length; i++) for (let j = i + 1; j < out.length; j++) expect(overlap(out[i], out[j])).toBe(false);
    expect(out[0]).toMatchObject({ anchor: 'start', x: 104 });
  });
  it('a label that would leave the right edge goes left of its line', () => {
    const [a] = layoutLanes([{ x: 980, w: 100 }], 0, 1000);
    expect(a).toMatchObject({ anchor: 'end', x: 976, x1: 976, lane: 0 });
  });
  it('the left side is tried in the same lane before a new lane', () => {
    const out = layoutLanes([{ x: 500, w: 100 }, { x: 520, w: 100 }, { x: 990, w: 80 }], 0, 1000);
    expect(out[1].lane).toBe(1);
    expect(out[2]).toMatchObject({ lane: 0, anchor: 'end' });
  });
});

describe('[2026-12-29] stackTags', () => {
  it('keeps tags on their lines when they are apart', () => {
    expect(stackTags([100, 50], 0, 200, 18)).toEqual([100, 50]);
  });
  it('moves near ones apart in the order of the lines', () => {
    expect(stackTags([105, 100, 100], 0, 200, 18)).toEqual([136, 100, 118]);
  });
  it('stays inside the pane at both ends', () => {
    expect(stackTags([198, 199], 0, 200, 18)).toEqual([173, 191]);
    expect(stackTags([1, 0], 0, 200, 18)).toEqual([27, 9]);
  });
  it('a short pane gets a smaller step; no tags, no result', () => {
    expect(stackTags([10, 10, 10], 0, 30, 18)).toEqual([5, 15, 25]);
    expect(stackTags([], 0, 30, 18)).toEqual([]);
  });
});
