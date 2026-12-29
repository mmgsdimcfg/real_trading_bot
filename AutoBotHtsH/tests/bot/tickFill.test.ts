/*
 * Update log
 * - [2026-12-29] type=test - today's tick holes: the rows of live_fill merged with a growing tick file (FillMerge, TickFeed at every
 *   step = the bars of the whole file), and PriceService asking r016 tickfill only for a chart that is looked at
 */
import { describe, expect, it, vi } from 'vitest';

vi.mock('electron', () => ({ app: { getPath: () => '.' }, dialog: {}, ipcMain: { handle: () => undefined, on: () => undefined } }));

import { PriceService } from '../../src/bot/main/prices';
import { TickFeed } from '../../src/bot/main/tickFeed';
import { FillMerge, liveFillPath } from '../../src/bot/shared/tickFill';
import type { FileHost } from '../../src/bot/main/host';
import type { R016Client } from '../../src/bot/main/control';

const DATE = new Date(Date.now() + 9 * 3600000).toISOString().slice(0, 10).replace(/-/g, '');
const H = 'recv_ts,code,bsop_date,trade_time,price,cntg_vol,acml_vol,ccld_dvsn,seln_cntg_csnu,shnu_cntg_csnu,askp1,bidp1,hour_cls_code,venue,session';
const hms = (i: number) => `09${String(Math.floor(i / 60)).padStart(2, '0')}${String(i % 60).padStart(2, '0')}`;
/** execution i (1..), one a second, one share each */
const line = (i: number, live = true) => `${live ? '2026' : ''},005830,${DATE},${hms(i)},${1000 + (i % 9)},1,${i},,${i},0,0,0,,KRX,regular`;
const seq = (a: number, b: number, live = true) => Array.from({ length: b - a + 1 }, (_, k) => line(a + k, live));
const text = (l: string[]) => [H, ...l].join('\n') + '\n';
const P = `/r/runtime/data/ticks/${DATE}/005830.csv`;

function host(files: Record<string, string>): FileHost {
  return {
    kind: 'local',
    connected: true,
    readdir: async () => [],
    stat: async (p) => (p in files ? { size: Buffer.byteLength(files[p]), mtime: files[p].length } : null),
    readRange: async (p, s, e) => {
      if (!(p in files)) throw Object.assign(new Error('x'), { code: 'ENOENT' });
      return Buffer.from(files[p]).subarray(s, e);
    },
    listPrefix: async () => [],
  };
}

describe('FillMerge', () => {
  it('puts the found rows between the collected ones, whatever the chunks', () => {
    for (const cut of [1, 7, 50, 120]) {
      const m = new FillMerge(text(seq(51, 150, false)), H);
      const raw = [...seq(1, 50), ...seq(151, 200)];
      const out: string[] = [];
      for (let i = 0; i < raw.length; i += cut) out.push(...m.push(raw.slice(i, i + cut)));
      out.push(...m.tail());
      expect(out.map((l) => +l.split(',')[6])).toEqual(Array.from({ length: 200 }, (_, k) => k + 1));
    }
  });
  it('a tail already handed out is not drawn twice when the collector writes the same executions', () => {
    const m = new FillMerge(text(seq(51, 80, false)), H);
    const out = [...m.push(seq(1, 50)), ...m.tail(), ...m.push(seq(70, 100)), ...m.tail()];
    expect(out.map((l) => +l.split(',')[6])).toEqual(Array.from({ length: 100 }, (_, k) => k + 1));
  });
  it('says so when the collector writes older executions the found tail did not have', () => {
    const m = new FillMerge(text(seq(53, 60, false)), H);
    m.push(seq(1, 50));
    m.tail();
    expect(m.missing).toBe(2);
    m.push(seq(51, 60));
    expect(m.conflict).toBe(true);
  });
  it('rows with other columns are ignored', () => {
    expect(new FillMerge('a,b\n1,2\n', H).push(seq(1, 3))).toHaveLength(3);
  });
});

describe('TickFeed with live_fill', () => {
  it('draws the same bars as the whole file, also while the collected file grows', async () => {
    const whole = new TickFeed(host({ [P]: text(seq(1, 900)) }), () => '/r');
    const want = await whole.bars(DATE, '005830', 60);
    const files: Record<string, string> = { [P]: text(seq(1, 200)) };
    const feed = new TickFeed(host(files), () => '/r');
    await feed.bars(DATE, '005830', 60);
    files[P] = text([...seq(1, 200), ...seq(701, 720)]);
    files[liveFillPath(P)] = text(seq(201, 700, false));
    feed.recheck(DATE, '005830');
    await feed.bars(DATE, '005830', 60);
    files[P] = text([...seq(1, 200), ...seq(701, 900)]);
    const got = await feed.bars(DATE, '005830', 60);
    const ten = await feed.bars(DATE, '005830', 10); // a size asked for later is built from the same rows
    const wantTen = await whole.bars(DATE, '005830', 10);
    expect(got.ok && want.ok && got.bars).toEqual(want.ok && want.bars);
    expect(ten.ok && wantTen.ok && ten.bars).toEqual(wantTen.ok && wantTen.bars);
    expect(want.ok && want.bars.length).toBeGreaterThan(10);
  });
  it('is built again when the collector writes executions older than the found tail', async () => {
    const files: Record<string, string> = { [P]: text(seq(1, 200)), [liveFillPath(P)]: text(seq(203, 260, false)) };
    const feed = new TickFeed(host(files), () => '/r');
    await feed.bars(DATE, '005830', 10);
    files[P] = text(seq(1, 300));
    const got = await feed.bars(DATE, '005830', 10);
    const want = await new TickFeed(host({ [P]: text(seq(1, 300)) }), () => '/r').bars(DATE, '005830', 10);
    expect(got.ok && got.bars).toEqual(want.ok && want.bars);
  });
});

describe('PriceService asks for a fill only when the chart is looked at', () => {
  const make = (answer: () => unknown) => {
    const files: Record<string, string> = { [P]: text([...seq(1, 200), ...seq(1201, 1300)]) };
    const calls: string[][] = [];
    const client = {
      run: async (args: string[]) => {
        calls.push(args);
        return args[0] === 'tickfill' ? answer() : { ok: false, error: 'no bars' };
      },
    } as unknown as R016Client;
    return { files, calls, svc: new PriceService(host(files), () => '/r', () => client) };
  };
  const req = { date: DATE, code: '005830', kind: 'tick' as const, n: 60 };
  const fills = (c: string[][]) => c.filter((a) => a[0] === 'tickfill').length;

  it('background requests never do; a looked-at one draws the found rows next time', async () => {
    const t = make(() => {
      t.files[liveFillPath(P)] = text(seq(201, 1200, false));
      return { ok: true, data: { ok: true, complete: true } };
    });
    const a = await t.svc.get(req, false);
    expect([fills(t.calls), a.filling]).toEqual([0, undefined]);
    const b = await t.svc.get({ ...req, fill: true }, false);
    expect(b.filling).toBe(true);
    await new Promise((r) => setTimeout(r, 5));
    const c = await t.svc.get({ ...req, fill: true }, false);
    expect(fills(t.calls)).toBe(1); // complete: not again for a while
    expect(c.filling).toBeUndefined();
    const vol = (r: typeof c) => r.bars.reduce((x, y) => x + (y.bad ? 0 : y.v), 0);
    expect(vol(b)).toBeLessThan(400);
    expect(vol(c)).toBeGreaterThan(1200);
    expect((c.gaps || []).some(([x]) => x < Date.parse(`${DATE.slice(0, 4)}-${DATE.slice(4, 6)}-${DATE.slice(6)}T09:20:00+09:00`))).toBe(false);
  });
  it('a hole shorter than three minutes is filled too, a whole day asks for nothing', async () => {
    const t = make(() => ({ ok: true, data: { ok: true, complete: true } }));
    const all = [...seq(1, 60 * 59)];
    t.files[P] = text(all);
    const now = vi.spyOn(Date, 'now').mockReturnValue(Date.parse(`${DATE.slice(0, 4)}-${DATE.slice(4, 6)}-${DATE.slice(6)}T09:59:30+09:00`));
    await t.svc.get({ ...req, fill: true }, true);
    expect(fills(t.calls)).toBe(0);
    t.files[P] = text([...all.slice(0, 500), ...all.slice(590)]);
    t.svc.resetAll();
    await t.svc.get({ ...req, fill: true }, true);
    expect(fills(t.calls)).toBe(1);
    now.mockRestore();
  });
  it('a file with its header only: filling is said on the error too, then the found rows are drawn', async () => {
    const t = make(() => {
      t.files[liveFillPath(P)] = text(seq(1, 400, false));
      return { ok: true, data: { ok: true, complete: true } };
    });
    t.files[P] = H + '\n';
    const a = await t.svc.get({ ...req, fill: true }, false);
    expect([a.ok, a.filling]).toEqual([false, true]);
    await new Promise((r) => setTimeout(r, 5));
    const b = await t.svc.get({ ...req, fill: true }, false);
    expect([b.ok, b.bars.length > 5]).toEqual([true, true]);
  });
  it('an older server is asked once, a failure is said and not repeated at once', async () => {
    const old = make(() => ({ ok: false, error: "invalid choice: 'tickfill'" }));
    for (let i = 0; i < 3; i++) (await old.svc.get({ ...req, fill: true }, false), await new Promise((r) => setTimeout(r, 2)));
    expect(fills(old.calls)).toBe(1);
    const bad = make(() => ({ ok: false, error: 'busy' }));
    await bad.svc.get({ ...req, fill: true }, false);
    await new Promise((r) => setTimeout(r, 2));
    expect((await bad.svc.get({ ...req, fill: true }, false)).note).toContain('busy');
    expect(fills(bad.calls)).toBe(1);
  });
});
