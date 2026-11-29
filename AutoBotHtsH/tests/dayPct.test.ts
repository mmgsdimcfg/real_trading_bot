/*
 * Update log
 * - [2026-11-29] type=test - InvestorPanel.dayPct: the day's change in % from the close and its change against the previous close
 */

import { describe, expect, it } from 'vitest';
import { dayPct } from '../src/renderer/src/components/InvestorPanel';

describe('dayPct', () => {
  it('change / previous close', () => {
    expect(dayPct({ close: 19670, change: 110 })!.toFixed(2)).toBe('0.56');
    expect(dayPct({ close: 18310, change: -530 })!.toFixed(2)).toBe('-2.81');
    expect(dayPct({ close: 100, change: 0 })).toBe(0);
  });
  it('unknown close / change: null', () => {
    expect(dayPct({ close: 100 })).toBeNull();
    expect(dayPct({ change: 5 })).toBeNull();
    expect(dayPct({ close: 5, change: 5 })).toBeNull();
  });
});
