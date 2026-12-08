// Update log
// - [2026-12-08] type=test (column order: validColOrder / moveColIndex)

import { describe, expect, it } from 'vitest';
import { COL_MAX, COL_MIN, moveColIndex, validColOrder, validColWidths } from '../src/renderer/src/components/useColWidths';

describe('validColWidths', () => {
  it('accepts n widths in range, rounded', () => {
    expect(validColWidths([40.4, 100, 250.6], 3)).toEqual([40, 100, 251]);
  });
  it('drops a list of another length, out of range values and non-numbers', () => {
    expect(validColWidths([40, 100], 3)).toBeNull();
    expect(validColWidths([COL_MIN - 1, 100, 100], 3)).toBeNull();
    expect(validColWidths([COL_MAX + 1, 100, 100], 3)).toBeNull();
    expect(validColWidths(['40', 100, 100], 3)).toBeNull();
    expect(validColWidths([NaN, 100, 100], 3)).toBeNull();
    expect(validColWidths(null, 3)).toBeNull();
  });
});

// [2026-12-08] (user) column order: a stored order must be a permutation; moving keeps the rest in place

describe('column order', () => {
  it('accepts only a permutation of 0..n-1', () => {
    expect(validColOrder([2, 0, 1], 3)).toEqual([2, 0, 1]);
    expect(validColOrder([0, 0, 1], 3)).toBeNull();
    expect(validColOrder([0, 1], 3)).toBeNull();
    expect(validColOrder([0, 1, 3], 3)).toBeNull();
    expect(validColOrder('x', 3)).toBeNull();
  });
  it('drop to the right goes after the target, to the left before it', () => {
    expect(moveColIndex([0, 1, 2, 3], 0, 2)).toEqual([1, 2, 0, 3]);
    expect(moveColIndex([0, 1, 2, 3], 3, 1)).toEqual([0, 3, 1, 2]);
    expect(moveColIndex([0, 1, 2, 3], 1, 1)).toEqual([0, 1, 2, 3]);
  });
});
