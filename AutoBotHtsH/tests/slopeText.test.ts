/*
 * Update log
 * - [2026-11-29] type=test - slope label of a drawn trend line (PriceChart.slopeText): total change from the left end to the right
 *   end, the bars between, the change per bar; the order of the two clicks does not matter
 */

import { describe, expect, it } from 'vitest';
import { angleText, slopeText } from '../src/renderer/src/components/PriceChart';

describe('slopeText', () => {
  it('total change, bars and change per bar', () => {
    expect(slopeText({ t1: 1, p1: 4000, t2: 13, p2: 4050 }, 12)).toBe('+1.25% / 12봉 (봉당 +0.10%)');
    expect(slopeText({ t1: 1, p1: 4000, t2: 13, p2: 3960 }, 20)).toBe('-1.00% / 20봉 (봉당 -0.050%)');
  });

  it('drawn right to left: still left end -> right end', () => {
    expect(slopeText({ t1: 13, p1: 4050, t2: 1, p2: 4000 }, 12)).toBe('+1.25% / 12봉 (봉당 +0.10%)');
  });

  it('bars unknown / same bar: the total change only; no price: nothing', () => {
    expect(slopeText({ t1: 1, p1: 4000, t2: 13, p2: 4050 }, null)).toBe('+1.25%');
    expect(slopeText({ t1: 1, p1: 4000, t2: 1, p2: 4050 }, 0)).toBe('+1.25%');
    expect(slopeText({ t1: 1, p1: 0, t2: 2, p2: 10 }, 1)).toBe('');
  });
});

describe('angleText (screen angle, y grows downwards)', () => {
  it('up is positive, down negative, either click order', () => {
    expect(angleText(0, 100, 100, 0)).toBe('45°');
    expect(angleText(0, 0, 100, 100)).toBe('-45°');
    expect(angleText(100, 0, 0, 100)).toBe('45°');
    expect(angleText(0, 50, 200, 50)).toBe('0°');
    expect(angleText(0, 100, 373, 0)).toBe('15°');
    expect(angleText(5, 5, 5, 5)).toBe('');
  });
});
