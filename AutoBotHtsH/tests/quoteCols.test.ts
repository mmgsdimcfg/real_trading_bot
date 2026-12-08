// Update log
// - [2026-12-08] type=test (current price window trade list: column order kept / moved by drag; hidden columns)

import { describe, expect, it } from 'vitest';
import { colOrder, hiddenCols, moveCol } from '../src/renderer/src/components/MovableHead';

const ALL = ['time', 'price', 'chg', 'vol', 'str'] as const;

describe('trade list column order', () => {
  it('fills missing and drops unknown / repeated keys', () => {
    expect(colOrder(undefined, ALL)).toEqual([...ALL]);
    expect(colOrder(['vol', 'x', 'vol', 'time'], ALL)).toEqual(['vol', 'time', 'price', 'chg', 'str']);
  });
  it('drop to the right goes after the target, to the left before it', () => {
    expect(moveCol([...ALL], 'time', 'chg')).toEqual(['price', 'chg', 'time', 'vol', 'str']);
    expect(moveCol([...ALL], 'str', 'price')).toEqual(['time', 'str', 'price', 'chg', 'vol']);
    expect(moveCol([...ALL], 'vol', 'vol')).toEqual([...ALL]);
  });
});

describe('hidden columns', () => {
  it('keeps known keys and never hides every column', () => {
    expect(hiddenCols(['vol', 'x'], ALL)).toEqual(['vol']);
    expect(hiddenCols([...ALL], ALL)).toEqual([]);
    expect(hiddenCols(undefined, ALL)).toEqual([]);
  });
});
