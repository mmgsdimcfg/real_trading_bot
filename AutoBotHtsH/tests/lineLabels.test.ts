// [2026-11-24] line name tags: placed on their line, away from candles / other lines / tags
import { describe, expect, it } from 'vitest';
import { indexBarLayout, placeLineLabels, stackLabelsRight, stackTagWidth, tagWidth, type Box, type LabelLine } from '../src/renderer/src/components/lineLabels';

const area: Box = { x: 0, y: 0, w: 400, h: 200 };
const flat = (name: string, y: number): LabelLine => ({ name, pts: Array.from({ length: 81 }, (_, i) => [i * 5, y] as [number, number]) });
const hit = (a: Box, b: Box) => a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;

describe('indexBarLayout', () => {
  it.each([0, 26])('keeps a column after 1000 bars with cloud shift %i', (shift) => {
    const lines = ['MA200', '볼린저 중'].map(name => ({ ...flat(name, 80), value: '1,234,567' }));
    const { slot, barRight } = indexBarLayout(area.w, 1000, shift, 0, stackTagWidth(lines).w);
    expect(slot * 1000).toBeCloseTo(barRight);
    const tags = stackLabelsRight(lines, barRight + 6, area)!;
    expect(tags.map(t => t.x)).toEqual([barRight + 6, barRight + 6]);
    expect(hit(tags[0], tags[1])).toBe(false);
    // (user 2026-12-24) no blank strip right of the tag column, with or without the cloud
    expect(area.w - (tags[0].x + tags[0].w)).toBeLessThanOrEqual(6);
  });

  it('(user 2026-12-24) with tags the strip is the tag column only, also with the cloud; without tags the cloud slots stay', () => {
    expect(indexBarLayout(1000, 80, 26, 0, 115)).toEqual({ slot: 875 / 80, barRight: 875 });
    expect(indexBarLayout(1000, 80, 0, 0, 115)).toEqual({ slot: 875 / 80, barRight: 875 });
    expect(indexBarLayout(1000, 80, 20, 0, 0)).toEqual({ slot: 10, barRight: 800 });
    expect(indexBarLayout(1000, 100, 0, 0, 0)).toEqual({ slot: 10, barRight: 1000 });
  });
});

describe('placeLineLabels', () => {
  it('puts each tag next to its own line, newest side first', () => {
    const [t] = placeLineLabels([flat('MA5', 100)], [], [], area);
    expect(t.name).toBe('MA5');
    expect(t.y + t.h <= 100 || t.y >= 100).toBe(true);
    expect(Math.abs(t.y + (t.y < 100 ? t.h : 0) - 100)).toBeLessThanOrEqual(3);
    expect(t.x).toBeGreaterThan(300);
  });
  it('moves away from candles on the right and from the other tag', () => {
    const candles: Box[] = Array.from({ length: 20 }, (_, i) => ({ x: 300 + i * 5, y: 60, w: 3, h: 80 }));
    const tags = placeLineLabels([flat('MA5', 100), flat('MA20', 104)], candles, [], area);
    expect(tags).toHaveLength(2);
    for (const t of tags) expect(candles.some((c) => hit(c, t))).toBe(false);
    expect(hit(tags[0], tags[1])).toBe(false);
  });
  it('skips the legend block', () => {
    const [t] = placeLineLabels([flat('VWAP', 20)], [], [{ x: 0, y: 0, w: 400, h: 10 }, { x: 0, y: 0, w: 400, h: 16 }], area);
    expect(t.y).toBeGreaterThanOrEqual(16);
  });
});

describe('placeLineLabels value', () => {
  it('carries the value and widens the tag for it', () => {
    const [a] = placeLineLabels([flat('MA5', 100)], [], [], area);
    const [b] = placeLineLabels([{ ...flat('MA5', 100), value: '70,450' }], [], [], area);
    expect(b.value).toBe('70,450');
    expect(b.w).toBeGreaterThan(a.w);
  });
});

import { placeNoteBox } from '../src/renderer/src/components/lineLabels';

describe('placeNoteBox', () => {
  const pane: Box = { x: 0, y: 0, w: 600, h: 300 };
  const band = (y: number, h: number): Box[] => Array.from({ length: 120 }, (_, k) => ({ x: k * 5, y, w: 3, h }));
  it('goes under the candles when they fill the top of the pane', () => {
    const p = placeNoteBox({ x: 300, y: 30 }, 200, 60, band(10, 100), [], [], pane);
    expect(p.y).toBeGreaterThanOrEqual(110);
  });
  it('goes above the candles when they fill the bottom of the pane', () => {
    const p = placeNoteBox({ x: 300, y: 180 }, 200, 60, band(190, 100), [], [], pane);
    expect(p.y + 60).toBeLessThanOrEqual(190);
  });
  it('keeps off a line and a blocked box, and stays inside the pane', () => {
    const line: [number, number][] = Array.from({ length: 120 }, (_, k) => [k * 5, 250]);
    const p = placeNoteBox({ x: 590, y: 30 }, 200, 60, band(10, 100), [line], [{ x: 0, y: 110, w: 600, h: 40 }], pane);
    expect(p.x + 200).toBeLessThanOrEqual(600);
    expect(p.y).toBeGreaterThanOrEqual(150);
    expect(p.y + 60).toBeLessThan(250 - 3);
  });
  it('sees a line that crosses the box between two sample points', () => {
    // a steep line with points far apart: no point lies inside a box at x 250..450, the segment does
    const steep: [number, number][] = [[200, 0], [500, 300]];
    const p = placeNoteBox({ x: 350, y: 150 }, 100, 40, [], [steep], [], pane);
    const mid = (x: number) => x - 200; // the line's y at x
    const over = mid(p.x - 3) <= p.y + 40 + 3 && mid(p.x + 100 + 3) >= p.y - 3;
    expect(over).toBe(false);
  });
  it('uses free room away from the bell when every place around it is covered', () => {
    // candles fill x 150..450 over the whole height; the left part of the pane is empty
    const wall: Box[] = Array.from({ length: 60 }, (_, k) => ({ x: 150 + k * 5, y: 0, w: 3, h: 300 }));
    const p = placeNoteBox({ x: 300, y: 150 }, 100, 40, wall, [], [], pane);
    expect(p.x + 100 <= 150 || p.x >= 448).toBe(true);
  });
});

describe('[2026-12-18] stacked column reads value first', () => {
  it('right-aligns the values on the widest one and gives every tag the same width', () => {
    const lines = [{ ...flat('MA5', 50), value: '99,000' }, { ...flat('MA20', 90), value: '100,000' }];
    const tags = stackLabelsRight(lines, 300, area)!;
    expect(new Set(tags.map((t) => t.w)).size).toBe(1);
    expect(new Set(tags.map((t) => t.valW)).size).toBe(1);
    expect(tags[0].valW).toBe(stackTagWidth([{ name: '', value: '100,000' }]).valW);
    expect(tags[0].w).toBeGreaterThan(tags[0].valW! + 20);
  });
});

describe('[2026-12-14] stackLabelsRight (user 2026-12-14: the tags in the empty strip right of the newest bar)', () => {
  const area = { x: 0, y: 0, w: 600, h: 300 };
  const ln = (name: string, yEnd: number, value = '5,000'): LabelLine => ({ name, value, pts: [[100, yEnd + 5], [400, yEnd]] });
  it('one column, highest value (smallest y) on top, none overlapping, each near its height', () => {
    const lines = [ln('MA60', 150), ln('전환', 100), ln('MA20', 152), ln('기준', 120), ln('MA5', 151)];
    const p = stackLabelsRight(lines, 450, area)!;
    expect(p.map((t) => t.name)).toEqual(['전환', '기준', 'MA60', 'MA5', 'MA20']);
    expect(new Set(p.map((t) => t.x))).toEqual(new Set([450]));
    for (let k = 1; k < p.length; k++) expect(p[k].y).toBeGreaterThanOrEqual(p[k - 1].y + p[k - 1].h);
    expect(p[0].y).toBe(100 - 7);
    expect(p[1].y).toBe(120 - 7);
  });
  it('pushed up at the bottom edge, all inside the area', () => {
    const p = stackLabelsRight([ln('A', 296), ln('B', 297), ln('C', 298)], 450, area)!;
    expect(p[2].y + p[2].h).toBeLessThanOrEqual(300);
    expect(p[1].y + p[1].h).toBeLessThanOrEqual(p[2].y);
    expect(p[0].y + p[0].h).toBeLessThanOrEqual(p[1].y);
  });
  it('null when the strip is too narrow; a line ending outside the area gets no tag', () => {
    expect(stackLabelsRight([ln('볼린저 중', 100)], 560, area)).toBeNull();
    expect(stackLabelsRight([ln('MA200', -20), ln('MA5', 100)], 450, area)!.map((t) => t.name)).toEqual(['MA5']);
    expect(stackLabelsRight([], 450, area)).toEqual([]);
  });
  it('(Codex 42nd re-review) null when the column is taller than the area (no tag above the top)', () => {
    const small = { x: 0, y: 0, w: 600, h: 100 };
    const eight = Array.from({ length: 8 }, (_, i) => ln(`L${i}`, 10 + i));
    expect(stackLabelsRight(eight, 450, small)).toBeNull();
    const six = stackLabelsRight(eight.slice(0, 6), 450, small)!;   // 6 x 14 + 5 x 2 = 94 <= 100
    expect(Math.min(...six.map((t) => t.y))).toBeGreaterThanOrEqual(0);
    expect(Math.max(...six.map((t) => t.y + t.h))).toBeLessThanOrEqual(100);
  });
});
