import { describe, expect, it } from 'vitest';
import { BOT_TICK_IDLE_MS, BOT_TICK_POLL_MS, botTickPollMs, botTickRowsToBars, botTickSince, epochToKstIso, kstIsoToEpoch, spliceBotTicks } from '../src/shared/botTicks';

const COLS = ['t', 'o', 'h', 'l', 'c', 'v', 't2', 'bad'];
const row = (t: string, c: number, bad = 0, t2 = t): (string | number)[] => [t, c, c + 10, c, c, 100, t2, bad];

describe('bot tick file bars (r016 bars --kind tick)', () => {
  it('KST times both ways', () => {
    const t = kstIsoToEpoch('2026-12-22T09:00:14');
    expect(new Date(t).toISOString()).toBe('2026-12-22T00:00:14.000Z');
    expect(epochToKstIso(t)).toBe('2026-12-22T09:00:14');
    expect(Number.isNaN(kstIsoToEpoch('bad'))).toBe(true);
  });

  it('rows -> bars with the last print time and the invalid flag; broken rows are skipped', () => {
    const bars = botTickRowsToBars(COLS, [row('2026-12-22T09:00:14', 1000, 1, '2026-12-22T09:00:40'), row('2026-12-22T09:00:41', 1010), ['x', 1, 1, 1, 1, 1, 'x', 0], row('2026-12-22T09:01:00', 0)]);
    expect(bars).toHaveLength(2);
    expect(bars[0]).toMatchObject({ o: 1000, h: 1010, l: 1000, c: 1000, v: 100, bad: true });
    expect(bars[0].t2! - bars[0].t).toBe(26000);
    expect(bars[1].bad).toBeUndefined();
  });

  it('an older server answer without t2 / bad still gives bars', () => {
    const bars = botTickRowsToBars(['t', 'o', 'h', 'l', 'c', 'v'], [['2026-12-22T09:00:14', 1, 2, 1, 2, 5]]);
    expect(bars).toEqual([{ t: kstIsoToEpoch('2026-12-22T09:00:14'), o: 1, h: 2, l: 1, c: 2, v: 5 }]);
  });

  it('a refresh replaces every held bar from `since` on (bars sharing that time too) and appends the new ones', () => {
    const held = botTickRowsToBars(COLS, [row('2026-12-22T09:00:00', 1), row('2026-12-22T09:00:05', 2), row('2026-12-22T09:00:05', 3)]);
    const since = botTickSince(held)!;
    expect(since).toBe('2026-12-22T09:00:05');
    // the server answers both bars of 09:00:05 (the open one grew) + a new bar
    const fresh = botTickRowsToBars(COLS, [row('2026-12-22T09:00:05', 2), row('2026-12-22T09:00:05', 4), row('2026-12-22T09:00:09', 5)]);
    const next = spliceBotTicks(held, fresh, kstIsoToEpoch(since));
    expect(next.map((b) => b.c)).toEqual([1, 2, 4, 5]);
  });

  it('an empty or identical refresh keeps the same array (nothing to redraw)', () => {
    const held = botTickRowsToBars(COLS, [row('2026-12-22T09:00:00', 1), row('2026-12-22T09:00:05', 2)]);
    const since = kstIsoToEpoch(botTickSince(held));
    expect(spliceBotTicks(held, [], since)).toBe(held);
    expect(spliceBotTicks(held, botTickRowsToBars(COLS, [row('2026-12-22T09:00:05', 2)]), since)).toBe(held);
    // the same bar now marked invalid is a change
    expect(spliceBotTicks(held, botTickRowsToBars(COLS, [row('2026-12-22T09:00:05', 2, 1)]), since)).not.toBe(held);
  });

  it('refresh every 5 s while KRX trades (weekdays 09:00 - 15:40 KST), 60 s otherwise / minimised', () => {
    const at = (iso: string) => kstIsoToEpoch(iso);
    expect(botTickPollMs(at('2026-12-22T09:00:00'), false)).toBe(BOT_TICK_POLL_MS); // Tuesday
    expect(botTickPollMs(at('2026-12-22T15:39:59'), false)).toBe(BOT_TICK_POLL_MS);
    expect(botTickPollMs(at('2026-12-22T15:40:00'), false)).toBe(BOT_TICK_IDLE_MS);
    expect(botTickPollMs(at('2026-12-22T08:59:00'), false)).toBe(BOT_TICK_IDLE_MS);
    expect(botTickPollMs(at('2026-12-26T10:00:00'), false)).toBe(BOT_TICK_IDLE_MS); // Saturday
    expect(botTickPollMs(at('2026-12-22T10:00:00'), true)).toBe(BOT_TICK_IDLE_MS);
  });
});
