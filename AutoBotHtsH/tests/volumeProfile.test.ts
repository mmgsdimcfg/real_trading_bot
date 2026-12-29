import { describe, expect, it } from 'vitest';
import { stepAt, volumeProfile } from '../src/shared/volumeProfile';

const bar = (l: number, h: number, v: number) => ({ l, h, v });

describe('volumeProfile (매물대)', () => {
  it('spreads each bar over its low..high and keeps the total volume', () => {
    const p = volumeProfile([bar(100, 200, 1000), bar(100, 150, 500)], 4)!;
    expect(p.bins.map((b) => [b.lo, b.hi])).toEqual([[100, 125], [125, 150], [150, 175], [175, 200]]);
    expect(p.bins.map((b) => b.v)).toEqual([500, 500, 250, 250]);
    expect(p.total).toBeCloseTo(1500);
    expect(p.max).toBe(500);
    expect(p.poc).toBe(0);
  });
  it('puts one-price bars in their step, the highest price in the last one', () => {
    const p = volumeProfile([bar(100, 100, 10), bar(200, 200, 30), bar(150, 150, 5)], 2)!;
    expect(p.bins.map((b) => b.v)).toEqual([10, 35]);
    expect(p.poc).toBe(1);
  });
  it('one step when every bar has the same price', () => {
    const p = volumeProfile([bar(100, 100, 10), bar(100, 100, 5)], 12)!;
    expect(p.bins).toEqual([{ lo: 100, hi: 100, v: 15 }]);
  });
  it('null without volume; bars with bad values are left out', () => {
    expect(volumeProfile([], 10)).toBeNull();
    expect(volumeProfile([bar(1, 2, 0)], 10)).toBeNull();
    expect(volumeProfile([bar(NaN, 2, 5), bar(1, 2, 7)], 3)!.total).toBeCloseTo(7);
  });
  it('stepAt: the step of a price, upper step on a shared edge, -1 outside', () => {
    const p = volumeProfile([bar(100, 200, 1000)], 4)!;
    expect([100, 124, 125, 199, 200].map((x) => stepAt(p, x))).toEqual([0, 0, 1, 3, 3]);
    expect([99, 201, NaN].map((x) => stepAt(p, x))).toEqual([-1, -1, -1]);
  });
});
