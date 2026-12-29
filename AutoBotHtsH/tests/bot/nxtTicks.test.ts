/*
 * Update log
 * - [2026-12-29] type=test owner=claude - tick charts draw the NXT pre / after market prints of ticks/<date>/nxt, ask for a fill when some are
 *   missing and draw the rows found (live_fill/nxt); a minute chart says when the minutes after 15:30 could not be read
 */
import { describe, expect, it, vi } from 'vitest';

vi.mock('electron', () => ({ app: { getPath: () => '.' }, dialog: {}, ipcMain: { handle: () => undefined, on: () => undefined } }));

import { PriceService } from '../../src/bot/main/prices';
import { TickFeed, filledTickPath } from '../../src/bot/main/tickFeed';
import { liveFillPath } from '../../src/bot/shared/tickFill';
import type { FileHost } from '../../src/bot/main/host';
import type { R016Client } from '../../src/bot/main/control';

const DATE = new Date(Date.now() + 9 * 3600000).toISOString().slice(0, 10).replace(/-/g, '');
const H = 'recv_ts,code,bsop_date,trade_time,price,cntg_vol,acml_vol,ccld_dvsn,seln_cntg_csnu,shnu_cntg_csnu,askp1,bidp1,hour_cls_code,venue,session';
const D = `/r/runtime/data/ticks/${DATE}`;
const KRX = `${D}/009150.csv`;
const NXT = `${D}/nxt/009150.csv`;
const hms = (s: number) => [Math.floor(s / 3600), Math.floor((s % 3600) / 60), s % 60].map((v) => String(v).padStart(2, '0')).join('');
/** executions a..b: number i, one a second from `start`, one share each */
const seq = (start: number, a: number, b: number, live = true) =>
  Array.from({ length: b - a + 1 }, (_, k) => `${live ? '2026' : ''},009150,${DATE},${hms(start + a + k)},${1000 + ((a + k) % 9)},1,${a + k},,${a + k},0,0,0,,V,s`);
const text = (l: string[]) => [H, ...l].join('\n') + '\n';
const PRE = 8 * 3600;
const REG = 9 * 3600;
const AFT = 15 * 3600 + 40 * 60;
/** NXT day: 1-300 pre, 301-5000 regular (not stored), 5001- after (from 15:40:01) */
const aft = (a: number, b: number, live = true) => seq(AFT - 5000, a, b, live);
const hm = (t: number) => new Date(t + 9 * 3600000).toISOString().slice(11, 16);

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
const service = (files: Record<string, string>, run: (a: string[]) => unknown) => {
  const client = { run: async (a: string[]) => run(a) } as unknown as R016Client; // one connection
  return new PriceService(host(files), () => '/r', () => client);
};
const req = { date: DATE, code: '009150', kind: 'tick' as const, n: 60, nxt: true };

describe('NXT tick files', () => {
  it('paths of the filled copies', () => {
    expect(filledTickPath(NXT)).toBe(`${D}/filled/nxt/009150.csv`);
    expect(liveFillPath(NXT)).toBe(`${D}/live_fill/nxt/009150.csv`);
    expect(filledTickPath(KRX)).toBe(`${D}/filled/009150.csv`);
    expect(liveFillPath(KRX)).toBe(`${D}/live_fill/009150.csv`);
  });

  it('pre and after market are separate, without bars for the regular session between them', async () => {
    const f = new TickFeed(host({ [NXT]: text([...seq(PRE, 1, 300), ...seq(REG, 1000, 1100), ...aft(5001, 5300)]) }), () => '/r');
    const r = await f.nxtBars(DATE, '009150', 60);
    const times = r!.bars.map((b) => hm(b.t));
    expect(times.filter((t) => t < '09:00').length).toBe(5);
    expect(times.filter((t) => t >= '09:00' && t < '15:40')).toEqual([]);
    expect(times.filter((t) => t >= '15:40').length).toBe(6); // 5001 is in the middle of an exchange bar
    expect(r!.holes).toBe(false);
  });

  it('the tick chart goes on after 15:30, also while the file grows', async () => {
    const files: Record<string, string> = { [KRX]: text(seq(REG, 1, 600)), [NXT]: text(aft(5001, 5120)) };
    const s = service(files, () => ({ ok: false, error: 'x' }));
    const a = await s.get(req, false);
    files[NXT] = text(aft(5001, 5400));
    const b = await s.get(req, false);
    const after = (r: typeof a) => r.bars.filter((x) => hm(x.t) >= '15:40').length;
    expect(b.bars.filter((x) => hm(x.t) < '15:30').length).toBe(10);
    expect(after(a)).toBeGreaterThan(1);
    expect(after(b)).toBeGreaterThan(after(a));
    expect(b.bars.every((x, i) => !i || x.t >= b.bars[i - 1].t)).toBe(true);
  });

  it('a KRX-only symbol / no NXT file: as before', async () => {
    const s = service({ [KRX]: text(seq(REG, 1, 600)) }, () => ({ ok: false, error: 'x' }));
    expect((await s.get({ ...req, nxt: false }, false)).bars.length).toBe(10);
  });

  it('missing after-market executions are asked for and drawn', async () => {
    const files: Record<string, string> = { [KRX]: text(seq(REG, 1, 23400)), [NXT]: text([...aft(5001, 5100), ...aft(6001, 6200)]) };
    let fills = 0;
    const s = service(files, (a) => {
      if (a[0] !== 'tickfill') return { ok: false, error: 'x' };
      fills++;
      files[liveFillPath(NXT)] = text(aft(5101, 6000, false));
      return { ok: true, data: { ok: true, complete: true } };
    });
    const a = await s.get({ ...req, fill: true }, false);
    expect([a.filling, /NXT/.test(a.note || '')]).toEqual([true, true]);
    await new Promise((r) => setTimeout(r, 5));
    const b = await s.get({ ...req, fill: true }, false);
    expect([fills, b.filling]).toEqual([1, undefined]);
    const good = (r: typeof a) => r.bars.filter((x) => hm(x.t) >= '15:40' && !x.bad).length;
    expect(good(b)).toBeGreaterThan(good(a) + 10);
    expect(b.note || '').not.toMatch(/NXT/);
  });

  it('the chart window: pre + regular + after market, a refresh from the last bar keeps its gen, a late KRX print is a new one', async () => {
    const files: Record<string, string> = { [KRX]: text(seq(REG, 1, 600)), [NXT]: text(seq(PRE, 1, 300)) };
    const s = service(files, () => ({ ok: false, error: 'x' }));
    const get = async () => {
      const r = await s.windowTickBars(DATE, '009150', 60);
      if (!r.ok) throw new Error(r.error);
      return r;
    };
    const a = await get();
    expect([a.bars.length, hm(a.bars[0].t), a.holes]).toEqual([15, '08:00', false]);
    files[KRX] = text(seq(REG, 1, 700));
    const b = await get();
    expect([b.gen === a.gen, b.bars.length]).toEqual([true, 17]);
    files[NXT] = text([...seq(PRE, 1, 300), ...aft(5001, 5100)]);
    const c = await get();
    expect(hm(c.bars[c.bars.length - 1].t) >= '15:40').toBe(true);
    files[NXT] = text([...seq(PRE, 1, 300), ...aft(5001, 5200)]);
    const d = await get();
    expect([d.gen === c.gen, d.bars.length > c.bars.length]).toEqual([true, true]);
    files[KRX] = text(seq(REG, 1, 710));
    expect((await get()).gen).not.toBe(d.gen);
  });

  it('the chart window asks for a fill when executions are missing (KRX or NXT), not for a whole file', async () => {
    for (const [krx, nxt, want] of [
      [seq(REG, 1, 600), aft(5001, 5100), 0],
      [[...seq(REG, 1, 200), ...seq(REG, 400, 600)], aft(5001, 5100), 1],
      [seq(REG, 100, 600), [], 1],
      [seq(REG, 1, 600), [...aft(5001, 5100), ...aft(5300, 5400)], 1],
    ] as [string[], string[], number][]) {
      let fills = 0;
      const s = service({ [KRX]: text(krx), ...(nxt.length ? { [NXT]: text(nxt) } : {}) }, () => (fills++, { ok: true, data: { ok: true, complete: true } }));
      await s.windowTickBars(DATE, '009150', 60);
      await new Promise((r) => setTimeout(r, 2));
      await s.windowTickBars(DATE, '009150', 60);
      expect(fills).toBe(want); // complete: not again for a while
    }
  });

  it('a minute chart says that the minutes after 15:30 could not be read', async () => {
    const s = service({ [KRX]: text(seq(REG, 1, 23400)) }, () => ({ ok: false, error: 'EGW00201' }));
    const r = await s.get({ ...req, kind: 'min', n: 1 }, false);
    expect(r.error).toBe(undefined);
    expect(r.note).toMatch(/정규장 밖.*EGW00201/);
  });
});
