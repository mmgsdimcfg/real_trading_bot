/*
 * Update log
 * - [2026-12-24] type=test - The app's r009 tick bar port (src/bot/shared/r009Ticks.ts) against AutoBot r017 `_tick_bars_r009`:
 *   tests/bot/r009data/expected_r017.json was written by r017 itself (scratch generator, 2026-12-24) for a synthetic file (duplicates,
 *   late prints, missed prints, contradicting count / volume, missing counts, a torn row, price 0, counts that stop being cumulative,
 *   closing auction + post-close prints, a next-day print, CRLF) and the head of a real g011 file, at 1 / 3 / 5 / 60 ticks, regular
 *   session and all sessions. Also the main-process TickFeed reading a growing file in odd byte cuts, a tick size joining late,
 *   a rewrite under the bytes already read, and the r014 calendar parser
 * - [2026-12-24] type=test - (agy review 1) no whole-file re-reads with many hot sizes + a 1-tick chart, a transient stat failure is
 *   not "no tick file", a reset during a read stores nothing, a failed calendar read is retried after 30 s, BOM / non-finite numbers
 * - [2026-12-24] type=test - (agy re-review) a request queued before a reset does not run; stat null is decided by opening the file
 */

import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it, vi } from 'vitest';
import {
  DEFAULT_REGULAR,
  R009Builder,
  hmsPlus,
  parseCalendar,
  parseR009Line,
  r009Cols,
  r009Frame,
  regularHms,
} from '../../src/bot/shared/r009Ticks';
import { TickFeed } from '../../src/bot/main/tickFeed';
import type { FileHost } from '../../src/bot/main/host';
import type { Bar } from '../../src/bot/shared/price';

const FX = join(__dirname, 'r009data');
const expected: Record<string, (string | number)[][]> = JSON.parse(readFileSync(join(FX, 'expected_r017.json'), 'utf8'));
const FILES = ['synthetic_20261223.csv', 'real_005380_20261223.csv'];
const DAY = '20261223';

const iso = (t: number) => new Date(t + 9 * 3600000).toISOString().slice(0, 19);
const rows = (bars: Bar[]) => bars.map((b) => [iso(b.t), b.o, b.h, b.l, b.c, b.v, iso(b.t2 as number), b.bad ? 1 : 0]);

function build(text: string, n: number): R009Builder {
  const lines = text.split('\n').map((l) => (l.endsWith('\r') ? l.slice(0, -1) : l));
  const cols = r009Cols(lines[0]);
  const b = new R009Builder(n);
  for (const line of lines.slice(1)) {
    const t = parseR009Line(line, cols);
    if (t) b.ingest(t);
  }
  return b;
}

describe('r009 port = r017 bars', () => {
  for (const f of FILES) {
    const text = readFileSync(join(FX, f), 'utf8');
    for (const n of [1, 3, 5, 60]) {
      for (const scope of ['regular', 'all'] as const) {
        it(`${f} ${n} ticks ${scope}`, () => {
          const want = expected[`${f}/${n}/${scope}`];
          expect(want.length).toBeGreaterThan(0);
          const got = rows(r009Frame(build(text, n), DAY, scope === 'regular' ? DEFAULT_REGULAR : null));
          expect(got).toEqual(want);
        });
      }
    }
  }
  it('the synthetic file has invalid bars and missed-print volume (the cases are exercised)', () => {
    const want = expected['synthetic_20261223.csv/5/all'];
    expect(want.some((r) => r[7] === 1)).toBe(true);
    expect(want.some((r) => r[7] === 0)).toBe(true);
  });
});

/** a host over in-memory files whose visible size can grow */
function memHost(files: Map<string, Buffer>, visible: Map<string, number>): FileHost {
  return {
    kind: 'local',
    connected: true,
    async readdir() {
      return [];
    },
    async stat(p) {
      const b = files.get(p);
      if (!b) return null;
      const v = visible.get(p) ?? b.length;
      return { size: v, mtime: v };
    },
    async readRange(p, s, e) {
      const b = files.get(p);
      if (!b) throw Object.assign(new Error(`ENOENT: ${p}`), { code: 'ENOENT' });
      const v = visible.get(p) ?? b.length;
      return Buffer.from(b.subarray(s, Math.min(e, v)));
    },
    async listPrefix() {
      return [];
    },
  };
}

describe('TickFeed (main process, incremental)', () => {
  const path = `R/runtime/data/ticks/${DAY}/123456.csv`;
  const syn = readFileSync(join(FX, 'synthetic_20261223.csv'));

  // [2026-12-28] AutoBot g075: ticks/<date>/filled/<code>.csv
  it('the copy with the holes filled is read once it exists, and stays through a stat that fails for a moment', async () => {
    const full = path.replace('/123456.csv', '/filled/123456.csv');
    const files = new Map([[path, syn.subarray(0, Math.floor(syn.length / 2))]]);
    const feed = new TickFeed(memHost(files, new Map()), () => 'R');
    const now = vi.spyOn(Date, 'now');
    try {
      const t0 = 1_800_000_000_000;
      now.mockReturnValue(t0);
      const a = await feed.bars(DAY, '123456', 3);
      files.set(full, syn);
      now.mockReturnValue(t0 + 61_000);
      const b = await feed.bars(DAY, '123456', 3);
      expect(b.ok && rows(b.bars)).toEqual(expected['synthetic_20261223.csv/3/regular']);
      expect(a.ok && b.ok && a.gen !== b.gen).toBe(true); // the chart window loads the whole day again
      files.delete(full);
      now.mockReturnValue(t0 + 122_000);
      expect((await feed.bars(DAY, '123456', 3)).ok).toBe(false); // unreadable now: an error / no file, not half a day
      now.mockReturnValue(t0 + 123_000);
      expect((await feed.bars(DAY, '123456', 3)).ok).toBe(true); // really gone: the collected file again
    } finally {
      now.mockRestore();
    }
  });

  it('a file growing in odd cuts, a size asked later, ends at r017 bars', async () => {
    const files = new Map([[path, syn]]);
    const visible = new Map<string, number>();
    const feed = new TickFeed(memHost(files, visible), () => 'R');
    let gen = '';
    for (let cut = 1; cut < syn.length; cut += 997) {
      visible.set(path, cut);
      const r = await feed.bars(DAY, '123456', 3);
      expect(r.ok).toBe(true);
      if (r.ok) {
        if (gen) expect(r.gen).toBe(gen); // the same source all along
        gen = r.gen;
      }
      if (cut > syn.length / 2) await feed.bars(DAY, '123456', 5);
    }
    visible.set(path, syn.length);
    for (const n of [3, 5]) {
      const r = await feed.bars(DAY, '123456', n);
      expect(r.ok && rows(r.bars)).toEqual(expected[`synthetic_20261223.csv/${n}/regular`]);
    }
  });

  it('bytes already read change -> built again with a new generation', async () => {
    const half = syn.subarray(0, Math.floor(syn.length / 2));
    const files = new Map([[path, Buffer.from(half)]]);
    const feed = new TickFeed(memHost(files, new Map()), () => 'R');
    const a = await feed.bars(DAY, '123456', 5);
    // the whole file, but with its last already-read line changed (same length)
    const changed = Buffer.from(syn);
    const at = half.lastIndexOf(0x0a) - 5;
    changed[at] = changed[at] === 0x31 ? 0x32 : 0x31;
    files.set(path, changed);
    const b = await feed.bars(DAY, '123456', 5);
    expect(a.ok && b.ok).toBe(true);
    if (a.ok && b.ok) expect(b.gen).not.toBe(a.gen);
    const direct = rows(r009Frame(build(changed.toString('utf8'), 5), DAY, DEFAULT_REGULAR));
    expect(b.ok && rows(b.bars)).toEqual(direct);
  });

  it('a shrunk file is built again; a missing file says noFile', async () => {
    const files = new Map([[path, Buffer.from(syn)]]);
    const feed = new TickFeed(memHost(files, new Map()), () => 'R');
    const a = await feed.bars(DAY, '123456', 60);
    files.set(path, Buffer.from(syn.subarray(0, 5000)));
    const b = await feed.bars(DAY, '123456', 60);
    expect(a.ok && b.ok && a.gen !== b.gen).toBe(true);
    expect(await feed.bars(DAY, '654321', 60)).toMatchObject({ ok: false, noFile: true });
  });

  it('another host connection -> built again', async () => {
    const files = new Map([[path, Buffer.from(syn)]]);
    let sid = 's1';
    const feed = new TickFeed(memHost(files, new Map()), () => 'R', () => null, () => sid);
    const a = await feed.bars(DAY, '123456', 60);
    sid = 's2';
    const b = await feed.bars(DAY, '123456', 60);
    expect(a.ok && b.ok && a.gen !== b.gen).toBe(true);
    expect(b.ok && rows(b.bars)).toEqual(expected['synthetic_20261223.csv/60/regular']);
  });

  it('two first requests at once share one build', async () => {
    const files = new Map([[path, Buffer.from(syn)]]);
    const feed = new TickFeed(memHost(files, new Map()), () => 'R');
    const [a, b] = await Promise.all([feed.bars(DAY, '123456', 60), feed.bars(DAY, '123456', 60)]);
    expect(a.ok && b.ok && a.gen === b.gen).toBe(true);
  });

  it('the calendar of the host sets the regular hours (CSAT day 10:00 - 16:30)', async () => {
    const files = new Map([
      [path, Buffer.from(syn)],
      ['R/real_trading_bot/AutoBot/live_trading/r014_market_calendar.txt', Buffer.from(`${DAY} 10:00 16:30  # test\n`)],
    ]);
    const feed = new TickFeed(memHost(files, new Map()), () => 'R');
    const r = await feed.bars(DAY, '123456', 5);
    expect(r.ok && r.regular).toEqual(['100000', '163000']);
    if (r.ok) expect(r.bars.every((b) => iso(b.t2 as number).slice(11).replace(/:/g, '') >= '100000')).toBe(true);
  });
});

describe('TickFeed (agy review 1 fixes)', () => {
  const day = DAY;
  const path = `R/runtime/data/ticks/${day}/123456.csv`;
  const syn = readFileSync(join(FX, 'synthetic_20261223.csv'));

  /** memHost + readRange byte counter + a readdir of the ticks folder */
  function counted(files: Map<string, Buffer>) {
    const h = memHost(files, new Map());
    const st = { bytes: 0 };
    const rr = h.readRange.bind(h);
    h.readRange = async (p, a, b) => {
      const r = await rr(p, a, b);
      if (p === path) st.bytes += r.length;
      return r;
    };
    h.readdir = async (dir) =>
      [...files.keys()].filter((k) => k.startsWith(`${dir}/`)).map((k) => ({ name: k.slice(dir.length + 1), size: 0, mtime: 0, isDir: false }));
    return { h, st };
  }

  it('7 hot sizes + a 1-tick chart: a warm cycle on an unchanged file reads no whole file again', async () => {
    const files = new Map([[path, Buffer.from(syn)]]);
    const { h, st } = counted(files);
    const feed = new TickFeed(h, () => 'R');
    for (const n of [5, 10, 30, 60, 120, 300, 600, 1]) await feed.bars(day, '123456', n);
    await feed.warm(day);
    await feed.bars(day, '123456', 1);
    const before = st.bytes;
    for (let i = 0; i < 3; i++) {
      await feed.warm(day);
      await feed.bars(day, '123456', 1);
    }
    expect(st.bytes - before).toBeLessThan(2000); // fingerprint checks only, no replay of the 49 kB file
  });

  it('warm() does nothing while no tick chart asked', async () => {
    const files = new Map([[path, Buffer.from(syn)]]);
    const { h, st } = counted(files);
    const feed = new TickFeed(h, () => 'R');
    expect(await feed.warm(day)).toBe(0);
    expect(st.bytes).toBe(0);
  });

  it('stat null but the file opens = a transient error (feed kept, not noFile)', async () => {
    const files = new Map([[path, Buffer.from(syn)]]);
    const { h } = counted(files);
    const feed = new TickFeed(h, () => 'R');
    const a = await feed.bars(day, '123456', 60);
    const stat = h.stat.bind(h);
    h.stat = async () => null;
    const b = await feed.bars(day, '123456', 60);
    expect(b.ok).toBe(false);
    expect((b as { noFile?: boolean }).noFile).toBeUndefined();
    h.stat = stat;
    const c = await feed.bars(day, '123456', 60);
    expect(a.ok && c.ok && a.gen === c.gen).toBe(true); // the same feed (not rebuilt)
    // missing (local ENOENT) -> noFile; SFTP NO_SUCH_FILE (2) -> noFile; another open error -> an error, not noFile
    expect(await feed.bars(day, '654321', 60)).toMatchObject({ ok: false, noFile: true });
    const rr = h.readRange.bind(h);
    h.readRange = async () => {
      throw Object.assign(new Error('no such file'), { code: 2 });
    };
    expect(await feed.bars('20261222', '123456', 60)).toMatchObject({ ok: false, noFile: true });
    h.readRange = async () => {
      throw Object.assign(new Error('EBUSY'), { code: 'EBUSY' });
    };
    const d = await feed.bars('20261222', '123456', 60);
    expect(d.ok === false && !('noFile' in d && d.noFile)).toBe(true);
    h.readRange = rr;
  });

  it('a reset during a read: that read stores nothing', async () => {
    const files = new Map([[path, Buffer.from(syn)]]);
    const { h } = counted(files);
    let release: () => void = () => {};
    const gate = new Promise<void>((r) => (release = r));
    const stat = h.stat.bind(h);
    h.stat = async (p) => {
      if (p === path) await gate;
      return stat(p);
    };
    const feed = new TickFeed(h, () => 'R');
    const pending = feed.bars(day, '123456', 60);
    await new Promise((r) => setTimeout(r, 0));
    feed.reset();
    release();
    const r = await pending;
    expect(r.ok).toBe(false);
    // the next read builds from scratch and is complete
    const n = await feed.bars(day, '123456', 60);
    expect(n.ok && rows(n.bars)).toEqual(expected['synthetic_20261223.csv/60/regular']);
  });

  it('a request queued behind a read that a reset ended does not run beside a newer one', async () => {
    const files = new Map([[path, Buffer.from(syn)]]);
    const { h } = counted(files);
    let release: () => void = () => {};
    const gate = new Promise<void>((r) => (release = r));
    const stat = h.stat.bind(h);
    let calls = 0;
    h.stat = async (p) => {
      if (p === path && calls++ === 0) await gate;
      return stat(p);
    };
    const feed = new TickFeed(h, () => 'R');
    const a = feed.bars(day, '123456', 60);
    const b = feed.bars(day, '123456', 60); // queued behind a
    await new Promise((r) => setTimeout(r, 0));
    feed.reset();
    const c = feed.bars(day, '123456', 60); // after the reset
    release();
    const [ra, rb, rc] = await Promise.all([a, b, c]);
    expect(ra.ok).toBe(false);
    expect(rb.ok).toBe(false);
    expect(rc.ok && rows(rc.bars)).toEqual(expected['synthetic_20261223.csv/60/regular']);
  });

  it('a failed calendar read is asked again after 30 s', async () => {
    const files = new Map([[path, Buffer.from(syn)]]);
    const h = memHost(files, new Map());
    const feed = new TickFeed(h, () => 'R');
    const a = await feed.bars(day, '123456', 5);
    expect(a.ok && a.regular).toEqual(DEFAULT_REGULAR);
    files.set('R/real_trading_bot/AutoBot/live_trading/r014_market_calendar.txt', Buffer.from(`${day} 10:00 16:30\n`));
    const now = Date.now();
    const spy = vi.spyOn(Date, 'now').mockReturnValue(now + 31000);
    const b = await feed.bars(day, '123456', 5);
    spy.mockRestore();
    expect(b.ok && b.regular).toEqual(['100000', '163000']);
  });

  it('BOM header and non-finite numbers', () => {
    const c = r009Cols('\uFEFFbsop_date,trade_time,price,cntg_vol,acml_vol,seln_cntg_csnu,shnu_cntg_csnu');
    expect(c.date).toBe(0);
    const t = parseR009Line('20261223,090001,1e309,5,5,0,1', c);
    expect(t?.price).toBe(0);
  });
});

describe('r014 calendar / hours', () => {
  it('parses closed days, special hours; the first line of a date wins even when malformed', () => {
    const cal = parseCalendar(
      ['# c', '20261119 10:00 16:30 nxt_pre=none  # CSAT', '20261225 closed', '20270104 x', '20270104 10:00 15:30', '2026 9:00 9:00'].join('\n'),
    );
    expect(cal.get('20261119')).toEqual(['100000', '163000']);
    expect(cal.get('20261225')).toBeNull();
    expect(cal.has('20270104')).toBe(false);
    expect(regularHms(cal, '20261225')).toEqual(DEFAULT_REGULAR);
    expect(regularHms(null, '20261119')).toEqual(DEFAULT_REGULAR);
    expect(regularHms(cal, '20261119')).toEqual(['100000', '163000']);
  });
  it('hmsPlus', () => {
    expect(hmsPlus('153000', 10)).toBe('154000');
    expect(hmsPlus('235500', 10)).toBe('235959');
  });
});
