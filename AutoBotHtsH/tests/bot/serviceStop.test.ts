/*
 * Update log
 * - [2026-12-13] type=test - (Codex 33rd re-review) ctl:role primary: the answer read under the peer guard
 * - [2026-12-13] type=test - (Codex 32nd re-review) collector start / restart: a reconnect during the cross-host check or the other
 *   host's connection changed (peerGuard) -> not sent; a restart pinned to the extra-codes save; the prune delete only with the
 *   plan's connection and dates
 * - [2026-12-13] type=test - (Codex 29th re-review, user A: connection pinning) a start refused at the queue (a call ahead of it
 *   changes the connection); a re-check answered over a changed connection is not used (reason given); the watch-list write not
 *   sent after a reconnect during its dialog; no collector restart / r003 unknown after a reconnect during the read after the
 *   write; that read's failure reason
 * - [2026-12-13] type=test - (Codex 28th re-review) a late running re-check after a newer stopped and a later failed read ->
 *   notRunning; a late active at the end of the start check after a newer inactive -> not started; a start refused at the queue
 *   returns at once (lastAction, busy cleared, nothing sent); the watch-list restart pinned to the written connection
 * - [2026-12-13] type=test - (Codex 27th re-review) a reconnect during the cross-host guard -> the restart is not sent; the restart
 *   re-check answering running late after a newer read showed stopped -> notRunning; the read before a start timing out while a
 *   later read fails -> its own timeout reason; the re-check getting no answer -> watch-list unknown, no restart sent
 * - [2026-12-13] type=test - (Codex 26th re-review) r003 stopped during the cross-host guard -> the restart that requires a running
 *   bot reads again and sends nothing; a reconnect (hostId) after the command -> start / stop unconfirmed; the read before a
 *   start timing out reports its own reason (not an older error); slow reads never show an error, the last read at the end
 * - [2026-12-13] type=test - (Codex 25th re-review) a restart that requires a running bot does not take an older read in flight
 *   (running then, stopped now -> notRunning, nothing sent); an exit shown as the connection drops -> unconfirmed (not failed);
 *   a host switch while the settle answer is applied -> unconfirmed without the 1 s wait; slow reads: no screen error, the last
 *   read starts at the window end
 * - [2026-12-13] type=test - (Codex 24th re-review) every read taking 900 ms still confirms a normal start; the last read slower than
 *   1 s -> unconfirmed; a drop / host switch (clear) at the settle read -> unconfirmed
 * - [2026-12-13] type=test - (Codex 23rd re-review) the start check observes to the end of its window: an exit at 4.5 s is caught, a
 *   normal start ends by the hard deadline (window + 1 s), a disconnect at the last read -> unconfirmed
 * - [2026-12-13] type=test - (Codex 22nd re-review) a forced read is not joined (the next read gets its own answer); a forced read
 *   answering past its deadline is not applied; the start check ends inside its window; a disconnect during it -> unconfirmed
 * - [2026-12-13] type=test - (Codex 21st re-review) the fake host ends a call at its timeout (as the real exec); a read past the settle
 *   time is not joined by the next read; a start confirmed by startOutcome: active -> read fails / never answers -> startUnconfirmed,
 *   process backend activating -> active = started, transitional to the end / auto-restart -> unconfirmed, an older server without
 *   running = started; a newer error is not cleared by an older success
 * - [2026-12-13] type=test - (Codex 20th re-review) a background read that never answers does not hold the stop's result and its
 *   late answer is not shown over the newer one; a restart the status then shows failed (no new last_exit) -> r003Restart failed;
 *   the status not read after the restart -> unconfirmed (not started)
 * - [2026-12-13] type=test - (Codex 19th re-review) a status read started before the stop and answered after it is not the stop's
 *   result (Windows: the stop ended the outside r003); a restart the bot ended right away -> watch-list r003Restart failed + reason
 * - [2026-12-13] type=test - (Codex 18th re-review) a stop judged by the status after it: an r003 outside the service left -> not ok;
 *   reads failing -> stopUnconfirmed + lastAction 정지 확인 불가; a bot known stopped in market hours -> no question, stop still sent
 * - [2026-12-13] type=test - (Codex 17th re-review) the market-hours confirmation of a stop without a status (this PC's KST clock:
 *   cancel sends nothing, OK sends the stop), a stop whose status reads keep failing afterwards, requireRunning: running false =
 *   notRunning / no status or no running field = notKnown, and the watch-list save -> restart offer -> the status loses its running
 *   field -> r003Restart 'unknown' (no restart sent) through the real IPC handler
 * - [2026-12-13] type=test - (Codex 16th re-review) main service(): a stop is sent even when the status read fails (the emergency
 *   stop must not end at a read error); a start / a restart still needs the status; the restart after a watch-list change
 *   (requireRunning) needs the fresh status to say running (a status without its running field is not proof)
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const ui = vi.hoisted(() => ({ answers: [] as number[], asked: [] as string[], handlers: new Map<string, (...a: unknown[]) => unknown>() }));

vi.mock('electron', () => ({
  dialog: {
    showMessageBox: vi.fn(async (o: { message: string }) => {
      ui.asked.push(o.message);
      return { response: ui.answers.length ? ui.answers.shift() : 1 };
    }),
  },
  ipcMain: { handle: (ch: string, fn: (...a: unknown[]) => unknown) => ui.handlers.set(ch, fn), on: vi.fn() },
}));

import { createControl, R016Client, SESSION_CHANGED } from '../../src/bot/main/control';

type Handler = (args: string[]) => unknown;

function host(
  h: Record<string, Handler>,
  opt: { honorTimeout?: boolean; connected?: () => boolean; onSend?: (d: Record<string, unknown>) => void; hostId?: () => string; beforeStart?: () => Promise<{ ok: boolean; peerGuard?: () => string | null }> } = {},
) {
  const calls: string[][] = [];
  let last: { lastAction?: { message: string }; status?: { external_r003?: unknown[] }; error?: string } = {};
  const client = R016Client.local(async (args, t) => {
    calls.push(args);
    const fn = h[args.slice(0, 2).join(' ')] || h[args[0]];
    if (!fn) return { out: JSON.stringify({ ok: false, error: `invalid choice: ${args[0]}` }), err: '', code: 2 };
    // [2026-12-13] a call ends at its timeout, as the real exec does
    let timer: ReturnType<typeof setTimeout> | undefined;
    const v = (await Promise.race([fn(args), ...(opt.honorTimeout === false ? [] : [new Promise((res) => (timer = setTimeout(() => res({ ok: false, error: 'timeout' }), t)))])])) as { ok?: boolean };
    clearTimeout(timer);
    return { out: JSON.stringify(v), err: '', code: v.ok === false ? 3 : 0 };
  });
  // (connection pinning) the app's hostId is the active client's sessionId()
  if (opt.hostId) client.session = opt.hostId;
  const control = createControl({
    client: () => client,
    isConnected: () => (opt.connected ? opt.connected() : true),
    hostId: opt.hostId,
    beforeStart: opt.beforeStart,
    pollMs: () => 1e9,
    hostLabel: () => '이 PC',
    send: (ch: string, d: unknown) => {
      if (ch === 'control') {
        last = d as typeof last;
        opt.onSend?.(d as Record<string, unknown>);
      }
    },
    win: () => null,
    reloadConditions: async () => undefined,
  });
  return { client, calls, control, last: () => last, sent: (verb: string) => calls.some((c) => c[0] === verb) };
}

const stopped = { generated_at: '2026-12-13T20:00:00', service: { available: true, active_state: 'inactive' }, running: false, external_r003: [] };
const running = { ...stopped, service: { available: true, active_state: 'active' }, running: true };
const noField = (() => {
  const o = { ...running } as Record<string, unknown>;
  delete o.running;
  return o;
})();
const fail = { ok: false, error: 'status 실패' };

beforeEach(() => {
  ui.answers.length = 0;
  ui.asked.length = 0;
});
afterEach(() => {
  vi.useRealTimers();
});

describe('[2026-12-13] main service() and the bot status read', () => {
  it('stop: the status read fails -> the stop is still sent', async () => {
    let n = 0;
    const h = host({ status: () => (n++ === 0 ? fail : stopped), stop: () => ({ ok: true }) });
    const r = await h.control.service('stop', {}, true);
    expect(h.sent('stop')).toBe(true);
    expect(r.ok).toBe(true);
  });
  it('stop without a status during market hours (this PC\'s KST clock): cancel sends nothing, OK sends the stop', async () => {
    vi.useFakeTimers({ toFake: ['Date'] });
    vi.setSystemTime(new Date('2026-12-14T01:00:00Z')); // Mon 10:00 KST
    let n = 0;
    const h = host({ status: () => (n++ % 2 === 0 ? fail : stopped), stop: () => ({ ok: true }) });
    ui.answers.push(1);
    const r1 = await h.control.service('stop', {});
    expect(r1.cancelled).toBe(true);
    expect(ui.asked.join()).toContain('장중에 정지');
    expect(h.sent('stop')).toBe(false);
    n = 0;
    ui.answers.push(0);
    const r2 = await h.control.service('stop', {});
    expect(r2.ok).toBe(true);
    expect(h.sent('stop')).toBe(true);
  });
  it('stop: the status reads keep failing after the stop -> the stop was sent and the call ends (no hang)', async () => {
    vi.useFakeTimers();
    const h = host({ status: () => fail, stop: () => ({ ok: true }) });
    const p = h.control.service('stop', {}, true);
    await vi.advanceTimersByTimeAsync(120_000);
    const r = await p;
    expect(h.sent('stop')).toBe(true);
    expect(r.ok).toBe(true);
    expect(r.stopUnconfirmed).toBe(true);                             // (Codex 18th) sent, but not confirmed stopped
    expect(h.last().lastAction?.message).toContain('정지 확인 불가');
  });
  it('stop: an r003 outside the service is left after the stop -> not ok, "아직 실행 중"', async () => {
    const ext = { ...stopped, external_r003: [{ pid: 9, cmdline: 'python r003' }] };
    const h = host({ status: () => ext, stop: () => ({ ok: true }) });
    const r = await h.control.service('stop', {}, true);
    expect(h.sent('stop')).toBe(true);
    expect(r.ok).toBe(false);
    expect(r.error).toContain('서비스 밖 r003 1개');
  });
  it('stop of a bot known stopped during market hours: no market-hours question, the stop is still sent', async () => {
    vi.useFakeTimers({ toFake: ['Date'] });
    vi.setSystemTime(new Date('2026-12-14T01:00:00Z')); // Mon 10:00 KST
    const h = host({ status: () => ({ ...stopped, generated_at: '2026-12-14T10:00:00' }), stop: () => ({ ok: true }) });
    const r = await h.control.service('stop', {});
    expect(ui.asked).toEqual([]);
    expect(h.sent('stop')).toBe(true);
    expect(r.ok).toBe(true);
    expect(h.last().lastAction?.message).toContain('이미 정지 상태');
  });
  it('start: the status read fails -> nothing is sent', async () => {
    const h = host({ status: () => fail, start: () => ({ ok: true }) });
    const r = await h.control.service('start', {}, true);
    expect(r.ok).toBe(false);
    expect(h.sent('start')).toBe(false);
  });
  it('restart that requires a running bot: running false = notRunning; no running field / no status = notKnown; nothing sent', async () => {
    for (const [st, want] of [[stopped, 'notRunning'], [noField, 'notKnown'], [fail, 'notKnown']] as const) {
      const h = host({ status: () => st, restart: () => ({ ok: true }) });
      const r = await h.control.service('restart', {}, true, true);
      expect(r[want]).toBe(true);
      expect(r[want === 'notRunning' ? 'notKnown' : 'notRunning']).toBeFalsy();
      expect(h.sent('restart')).toBe(false);
    }
  });
  it('watch-list save -> restart offered while running -> the next status has no running field -> unknown, no restart', async () => {
    let n = 0;
    const h = host({ status: () => (n++ === 0 ? running : noField), 'watchlist set': () => ({ ok: true, count: 1 }), restart: () => ({ ok: true }) });
    ui.answers.push(0, 0); // 저장, 재시작
    const r = (await ui.handlers.get('ctl:watchlistSet')!({}, [{ code: '005930', name: '삼성전자' }])) as { ok: boolean; r003Restart?: string; r003RestartError?: string };
    expect(r.ok).toBe(true);
    expect(r.r003Restart).toBe('unknown');
    expect(r.r003RestartError).toContain('확인하지 못해');            // (Codex 28th) the reason is passed on
    expect(h.sent('restart')).toBe(false);
  });
  it('a status read started before the stop and answered after it is not the stop result (Windows: the outside r003 was ended)', async () => {
    const ext = { ...stopped, service: { available: true, active_state: 'inactive', backend: 'process' }, external_r003: [{ pid: 9 }] };
    let stopping = false;
    const late: (() => void)[] = [];
    const hRef: { h?: ReturnType<typeof host> } = {};
    const h = (hRef.h = host({
      // a read that starts while the stop runs describes the bot before it, and answers only after the stop returned
      status: () => (stopping ? new Promise((res) => late.push(() => res(ext))) : stopped),
      stop: async () => {
        stopping = true;
        void hRef.h!.control.refreshStatus(true);                   // a background-lane read (quickReload after the lock) in flight
        await new Promise((r) => setTimeout(r, 5));
        stopping = false;
        setTimeout(() => late.splice(0).forEach((f) => f()), 20);   // its answer comes after the stop returned
        return { ok: true };
      },
    }));
    const r = await h.control.service('stop', {}, true);
    expect(r.ok).toBe(true);
    expect(r.error).toBeUndefined();
  });
  it('watch-list save -> restart -> the bot ends right away -> r003Restart failed with the reason (not "started")', async () => {
    let n = 0;
    const ended = { ...stopped, generated_at: '2026-12-13T20:00:40', last_exit: { at: '2026-12-13T20:00:30', reason: 'closed_day' } };
    const h = host({ status: () => (n++ < 3 ? running : ended), 'watchlist set': () => ({ ok: true, count: 1 }), restart: () => ({ ok: true }) });
    ui.answers.push(0, 0); // 저장, 재시작
    const r = (await ui.handlers.get('ctl:watchlistSet')!({}, [{ code: '005930', name: '삼성전자' }])) as { ok: boolean; r003Restart?: string; r003RestartError?: string };
    expect(h.sent('restart')).toBe(true);
    expect(r.r003Restart).toBe('failed');
    expect(r.r003RestartError).toContain('바로 종료');
  });
  it('a background read queued before the stop never answers in time: the stop result does not wait for it, its late answer is not shown (Codex 20th)', async () => {
    const ext = { ...stopped, service: { available: true, active_state: 'inactive', backend: 'process' }, external_r003: [{ pid: 9 }] };
    let stopping = false;
    const late: (() => void)[] = [];
    const hRef: { h?: ReturnType<typeof host> } = {};
    const h = (hRef.h = host({
      status: () => (stopping ? new Promise((res) => late.push(() => res(ext))) : stopped),
      stop: async () => {
        stopping = true;
        void hRef.h!.control.refreshStatus(true);                   // a background read in flight, answered only much later
        await new Promise((r) => setTimeout(r, 5));
        stopping = false;
        return { ok: true };
      },
    }));
    const t0 = Date.now();
    const r = await h.control.service('stop', {}, true);
    expect(Date.now() - t0).toBeLessThan(3000);                    // the stop result did not wait for the old read
    expect(r.ok).toBe(true);
    expect(r.stopUnconfirmed).toBeUndefined();
    late.splice(0).forEach((f) => f());                             // the old read answers now (before the stop: outside r003)
    await new Promise((res) => setTimeout(res, 20));
    expect(h.last().status?.external_r003).toEqual([]);           // the newer status stays shown
  });
  it('watch-list save -> restart -> the status shows failed without a new last_exit -> r003Restart failed (not "started")', async () => {
    let n = 0;
    const down = { ...stopped, service: { available: true, active_state: 'failed' } };
    const h = host({ status: () => (n++ < 3 ? running : down), 'watchlist set': () => ({ ok: true, count: 1 }), restart: () => ({ ok: true }) });
    ui.answers.push(0, 0); // 저장, 재시작
    const r = (await ui.handlers.get('ctl:watchlistSet')!({}, [{ code: '005930', name: '삼성전자' }])) as { ok: boolean; r003Restart?: string; r003RestartError?: string };
    expect(h.sent('restart')).toBe(true);
    expect(r.r003Restart).toBe('failed');
    expect(r.r003RestartError).toContain('실행 중 아님');
  });
  it('watch-list save -> restart -> the status cannot be read after it -> r003Restart unconfirmed (not "started")', async () => {
    vi.useFakeTimers();
    let n = 0;
    const h = host({ status: () => (n++ < 3 ? running : fail), 'watchlist set': () => ({ ok: true, count: 1 }), restart: () => ({ ok: true }) });
    ui.answers.push(0, 0); // 저장, 재시작
    const p = ui.handlers.get('ctl:watchlistSet')!({}, [{ code: '005930', name: '삼성전자' }]) as Promise<{ ok: boolean; r003Restart?: string }>;
    await vi.advanceTimersByTimeAsync(60_000);
    const r = await p;
    expect(h.sent('restart')).toBe(true);
    expect(r.r003Restart).toBe('unconfirmed');
    expect(h.last().lastAction?.message).toContain('실행 확인 불가');
  });
});

describe('[2026-12-13] (Codex 21st re-review) the start check and reads bounded by the settle time', () => {
  const never = () => new Promise(() => undefined);
  /** status answers per phase: before the restart, then the list after it (the last one repeats) */
  function restartHost(afterReads: (() => unknown)[]) {
    let sent = false;
    let i = 0;
    const h = host({
      status: () => (!sent ? running : afterReads[Math.min(i++, afterReads.length - 1)]()),
      restart: () => {
        sent = true;
        return { ok: true };
      },
    });
    return h;
  }
  async function run(h: ReturnType<typeof host>, ms = 60_000) {
    vi.useFakeTimers();
    const p = h.control.service('restart', {}, true);
    await vi.advanceTimersByTimeAsync(ms);
    return p;
  }
  it('active, then the next read never answers -> startUnconfirmed; right after it a status read does not join the old read', async () => {
    let tail: () => unknown = never;
    const h = restartHost([() => running, () => tail()]);
    const r = await run(h);
    expect(r.ok).toBe(true);
    expect(r.startUnconfirmed).toBe(true);
    expect(h.last().lastAction?.message).toContain('실행 확인 불가');
    tail = () => stopped;
    let got: unknown = 'pending';
    void h.control.refreshStatus().then((s) => (got = s));
    await vi.advanceTimersByTimeAsync(1_000);
    expect(got).toMatchObject({ running: false });
  });
  it('active, then the reads fail -> startUnconfirmed (not started)', async () => {
    const r = await run(restartHost([() => running, () => fail]));
    expect(r.ok).toBe(true);
    expect(r.startUnconfirmed).toBe(true);
  });
  it('process backend activating -> active -> started', async () => {
    const act = { ...running, service: { available: true, active_state: 'activating', backend: 'process' } };
    const r = await run(restartHost([() => act, () => act, () => ({ ...running, service: { available: true, active_state: 'active', backend: 'process' } })]));
    expect(r.ok).toBe(true);
    expect(r.startUnconfirmed).toBeUndefined();
    expect(r.exitedAfterStart).toBeUndefined();
  });
  it('activating to the end of the settle time -> startUnconfirmed', async () => {
    const r = await run(restartHost([() => ({ ...running, service: { available: true, active_state: 'activating' } })]));
    expect(r.ok).toBe(true);
    expect(r.startUnconfirmed).toBe(true);
  });
  it('active, then auto-restart -> startUnconfirmed', async () => {
    const r = await run(restartHost([() => running, () => ({ ...running, service: { available: true, active_state: 'active', sub_state: 'auto-restart' } })]));
    expect(r.ok).toBe(true);
    expect(r.startUnconfirmed).toBe(true);
  });
  it('an older server without the running field, active -> started', async () => {
    const r = await run(restartHost([() => noField]));
    expect(r.ok).toBe(true);
    expect(r.startUnconfirmed).toBeUndefined();
    expect(r.exitedAfterStart).toBeUndefined();
  });
  it('a forced read is not joined: a read asked while it hangs gets its own answer (Codex 22nd)', async () => {
    let k = 0;
    const h = host({ status: () => (k++ === 0 ? never() : stopped) });
    void h.control.refreshStatus(false, true, Date.now() + 50);    // the verb's own read: hangs, ends at its deadline
    const s = await h.control.refreshStatus();
    expect(s).toMatchObject({ running: false });
  });
  it('a forced read answering past its deadline is not applied (Codex 22nd)', async () => {
    let release: (v: unknown) => void = () => undefined;
    const h = host({ status: () => new Promise((res) => (release = res)) }, { honorTimeout: false });
    const p = h.control.refreshStatus(false, true, Date.now() + 30);
    await new Promise((res) => setTimeout(res, 60));
    release(running);
    expect(await p).toBeNull();
    expect(h.last().status).toBeUndefined();
  });
  it('the start check ends by its hard deadline (window 5 s + 1 s), no read after it', async () => {
    vi.useFakeTimers();
    const h = restartHost([() => running]);
    let done = false;
    const p = h.control.service('restart', {}, true).then((r) => ((done = true), r));
    await vi.advanceTimersByTimeAsync(6_100);
    expect(done).toBe(true);
    const r = await p;
    expect(r.startUnconfirmed).toBeUndefined();
    expect(r.exitedAfterStart).toBeUndefined();
  });
  it('the bot exits 4.5 s after the start: the read at the window end sees it (Codex 23rd)', async () => {
    vi.useFakeTimers();
    let t0 = 0;
    const down = { ...stopped, service: { available: true, active_state: 'failed' } };
    const h = host({
      status: () => (!t0 || Date.now() - t0 < 4_500 ? running : down),
      restart: () => ((t0 = Date.now()), { ok: true }),
    });
    const p = h.control.service('restart', {}, true);
    await vi.advanceTimersByTimeAsync(10_000);
    const r = await p;
    expect(r.ok).toBe(true);
    expect(r.exitedAfterStart).toContain('실행 중 아님');
  });
  it('every status read takes 900 ms: a normal restart is still confirmed (Codex 24th)', async () => {
    vi.useFakeTimers();
    let sent = false;
    const times: number[] = [];
    const errors: unknown[] = [];
    const h = host(
      {
        status: () => {
          if (sent) times.push(Date.now());
          return new Promise((res) => setTimeout(() => res(running), 900));
        },
        restart: () => ((sent = true), { ok: true }),
      },
      { onSend: (d) => d.error && errors.push(d.error) },
    );
    const p = h.control.service('restart', {}, true);
    await vi.advanceTimersByTimeAsync(15_000);
    const r = await p;
    expect(r.ok).toBe(true);
    expect(r.startUnconfirmed).toBeUndefined();
    expect(r.exitedAfterStart).toBeUndefined();
    expect(errors).toEqual([]);                                     // a read cut at the window end never shows an error (Codex 26th)
    const lastAt = times[times.length - 1] - times[0];
    expect(lastAt >= 5_900 && lastAt < 5_950).toBe(true);           // the last read is the one at the window end
  });
  it('a restart that requires a running bot does not take an older read in flight: running then, stopped now -> notRunning (Codex 25th)', async () => {
    let k = 0;
    const h = host({
      status: () => (k++ === 0 ? new Promise((res) => setTimeout(() => res(running), 50)) : stopped),
      restart: () => ({ ok: true }),
    });
    void h.control.refreshStatus(true);                             // a background read from before the dialog: says running, late
    const r = await h.control.service('restart', {}, true, true);
    expect(r.notRunning).toBe(true);
    expect(h.sent('restart')).toBe(false);
  });
  it('r003 stopped during the cross-host guard: the restart that requires a running bot reads again and sends nothing (Codex 26th)', async () => {
    let stoppedNow = false;
    const h = host(
      { status: () => (stoppedNow ? stopped : running), restart: () => ({ ok: true }) },
      { beforeStart: async () => ((stoppedNow = true), { ok: true }) },
    );
    const r = await h.control.service('restart', {}, true, true);
    expect(r.notRunning).toBe(true);
    expect(h.sent('restart')).toBe(false);
  });
  it('a reconnect during the cross-host guard: the restart is not sent (Codex 27th)', async () => {
    let sid = 1;
    const h = host({ status: () => running, restart: () => ({ ok: true }) }, { hostId: () => `ssh#${sid}`, beforeStart: async () => ((sid = 2), { ok: true }) });
    const r = await h.control.service('restart', {}, true, true);
    expect(r.ok).toBe(false);
    expect(r.error).toContain('연결이 바뀌어');
    expect(h.sent('restart')).toBe(false);
  });
  it('the restart re-check answers running late, a newer read showed stopped meanwhile -> notRunning, nothing sent (Codex 27th)', async () => {
    let k = 0;
    const hRef: { h?: ReturnType<typeof host> } = {};
    const h = (hRef.h = host({
      status: () => {
        k++;
        if (k === 1) return running;                                // the read before the verb
        if (k === 2) {
          void hRef.h!.control.refreshStatus(true);                 // a newer background read, answered first
          return new Promise((res) => setTimeout(() => res(running), 50)); // the re-check: running, late
        }
        return stopped;
      },
      restart: () => ({ ok: true }),
    }));
    const r = await h.control.service('restart', {}, true, true);
    expect(r.notRunning).toBe(true);
    expect(h.sent('restart')).toBe(false);
  });
  it('re-check running late; a newer read showed stopped and a later one failed -> notRunning, nothing sent (Codex 28th)', async () => {
    let k = 0;
    const hRef: { h?: ReturnType<typeof host> } = {};
    const h = (hRef.h = host({
      status: () => {
        k++;
        if (k === 1) return running;
        if (k === 2) {
          void hRef.h!.control.refreshStatus(true).then(() => hRef.h!.control.refreshStatus(true)); // B stopped, then C fails
          return new Promise((res) => setTimeout(() => res(running), 50));                         // A: running, late
        }
        return k === 3 ? stopped : fail;
      },
      restart: () => ({ ok: true }),
    }));
    const r = await h.control.service('restart', {}, true, true);
    expect(r.notRunning).toBe(true);
    expect(h.sent('restart')).toBe(false);
  });
  it('the last start check read answers active late, a newer read showed failed meanwhile -> not started (Codex 28th)', async () => {
    vi.useFakeTimers();
    let t0 = 0;
    let fired = false;
    const down = { ...stopped, service: { available: true, active_state: 'failed' } };
    const hRef: { h?: ReturnType<typeof host> } = {};
    const h = (hRef.h = host({
      status: () => {
        if (fired) return down;
        if (t0 && Date.now() - t0 >= 5_000) {
          fired = true;
          void hRef.h!.control.refreshStatus(true);                 // a newer background read: failed
          return new Promise((res) => setTimeout(() => res(running), 300)); // the last check read: active, late
        }
        return running;
      },
      restart: () => ((t0 = Date.now()), { ok: true }),
    }));
    const p = h.control.service('restart', {}, true);
    await vi.advanceTimersByTimeAsync(10_000);
    const r = await p;
    expect(r.ok).toBe(true);
    expect(r.exitedAfterStart).toContain('실행 중 아님');
  });
  it('a start refused at the queue (connection changed after the checks) returns at once: lastAction, busy cleared (Codex 28th)', async () => {
    let sid = 1;
    let k = 0;
    const hRef: { h?: ReturnType<typeof host> } = {};
    const h = (hRef.h = host(
      { status: () => (++k, running), history: () => ((sid = 2), { ok: true }), restart: () => ({ ok: true }) },
      // a call queued ahead of the restart runs after the checks and the connection changes there
      { hostId: () => `ssh#${sid}`, beforeStart: async () => (void hRef.h!.client.run(['history']), { ok: true }) },
    ));
    const r = await h.control.service('restart', {}, true, true);
    expect(r.ok).toBe(false);
    expect(r.error).toContain('명령 안 보냄');
    expect(h.sent('restart')).toBe(false);
    expect(h.last().lastAction?.message).toContain('명령 안 보냄');
    expect((h.last() as { busy?: unknown }).busy).toBeNull();
    expect(k).toBe(2);                                              // no settle reads after the refusal
  });
  it('(connection pinning) the connection changes during the re-check read: its answer is not used, nothing sent, the reason given', async () => {
    let sid = 1;
    let k = 0;
    const h = host({ status: () => (++k === 2 ? ((sid = 2), running) : running), restart: () => ({ ok: true }) }, { hostId: () => `ssh#${sid}` });
    const r = await h.control.service('restart', {}, true, true);
    expect(r.ok).toBe(false);
    expect(r.error).toContain('연결이 바뀌어 상태 응답을 쓰지 않았습니다');
    expect(h.sent('restart')).toBe(false);
    expect((h.last() as { busy?: unknown }).busy).toBeNull();
  });
  it('watch-list save on one connection, the connection changes while the restart dialog is open -> unknown, nothing sent (Codex 28th)', async () => {
    const h = host(
      { status: () => running, 'watchlist set': () => ({ ok: true, count: 1 }), restart: () => ({ ok: true }) },
      { hostId: () => (ui.asked.length >= 2 ? 'ssh#2' : 'ssh#1') }, // the 2nd dialog (재시작) is where it changes
    );
    ui.answers.push(0, 0); // 저장, 재시작
    const r = (await ui.handlers.get('ctl:watchlistSet')!({}, [{ code: '005930', name: '삼성전자' }])) as { r003Restart?: string; r003RestartError?: string };
    expect(r.r003Restart).toBe('unknown');
    expect(r.r003RestartError).toContain('연결이 바뀌어');
    expect(h.sent('restart')).toBe(false);
  });
  it('the read before a start gets no answer while a later read fails: the reason is its own timeout (Codex 27th)', async () => {
    vi.useFakeTimers();
    let k = 0;
    const hRef: { h?: ReturnType<typeof host> } = {};
    const h = (hRef.h = host({
      status: () => {
        if (k++ === 0) {
          void hRef.h!.control.refreshStatus(true);                 // a later read that fails at once
          return new Promise(() => undefined);
        }
        return { ok: false, error: 'later error' };
      },
      start: () => ({ ok: true }),
    }));
    const p = h.control.service('start', {}, true);
    await vi.advanceTimersByTimeAsync(31_000);
    const r = await p;
    expect(r.ok).toBe(false);
    expect(r.error).toContain('응답이 없습니다');
    expect(h.sent('start')).toBe(false);
  });
  it('watch-list save -> restart -> the re-check right before it gets no answer -> unknown, no restart sent (Codex 27th)', async () => {
    vi.useFakeTimers();
    let n = 0;
    const h = host({ status: () => (n++ < 2 ? running : new Promise(() => undefined)), 'watchlist set': () => ({ ok: true, count: 1 }), restart: () => ({ ok: true }) });
    ui.answers.push(0, 0); // 저장, 재시작
    const p = ui.handlers.get('ctl:watchlistSet')!({}, [{ code: '005930', name: '삼성전자' }]) as Promise<{ ok: boolean; r003Restart?: string }>;
    await vi.advanceTimersByTimeAsync(40_000);
    const r = await p;
    expect(r.r003Restart).toBe('unknown');
    expect(h.sent('restart')).toBe(false);
  });
  it('a reconnect (another SSH session) after the command -> start and stop unconfirmed (Codex 26th)', async () => {
    vi.useFakeTimers();
    for (const verb of ['restart', 'stop'] as const) {
      let sid = 1;
      let sent = false;
      const h = host(
        { status: () => (sent ? ((sid = 2), verb === 'stop' ? stopped : running) : running), restart: () => ((sent = true), { ok: true }), stop: () => ((sent = true), { ok: true }) },
        { hostId: () => `ssh#${sid}` },
      );
      const p = h.control.service(verb, {}, true);
      await vi.advanceTimersByTimeAsync(10_000);
      const r = await p;
      expect(r.ok).toBe(true);
      expect(verb === 'stop' ? r.stopUnconfirmed : r.startUnconfirmed).toBe(true);
    }
  });
  it('the read before a start gets no answer in time: its own reason, not an older error (Codex 26th)', async () => {
    vi.useFakeTimers();
    let k = 0;
    const h = host({ status: () => (k++ === 0 ? { ok: false, error: 'old error' } : new Promise(() => undefined)), start: () => ({ ok: true }) });
    await h.control.refreshStatus();
    expect(h.last().error).toBe('old error');
    const p = h.control.service('start', {}, true);
    await vi.advanceTimersByTimeAsync(31_000);
    const r = await p;
    expect(r.ok).toBe(false);
    expect(r.error).toContain('응답이 없습니다');
    expect(h.last().error).toContain('응답이 없습니다');
    expect(h.sent('start')).toBe(false);
  });
  it('an exit shown as the connection drops -> startUnconfirmed, not failed (Codex 25th)', async () => {
    vi.useFakeTimers();
    let sent = false;
    let up = true;
    const ended = { ...stopped, generated_at: '2026-12-13T20:00:40', last_exit: { at: '2026-12-13T20:00:30', reason: 'closed_day' } };
    const h = host(
      {
        status: () => {
          if (!sent) return running;
          up = false;
          return ended;
        },
        restart: () => ((sent = true), { ok: true }),
      },
      { connected: () => up },
    );
    const p = h.control.service('restart', {}, true);
    await vi.advanceTimersByTimeAsync(10_000);
    const r = await p;
    expect(r.ok).toBe(true);
    expect(r.startUnconfirmed).toBe(true);
    expect(r.exitedAfterStart).toBeUndefined();
    expect(h.last().lastAction?.message).toContain('실행 확인 불가');
  });
  it('the last read of the window takes more than 1 s -> startUnconfirmed (Codex 24th)', async () => {
    vi.useFakeTimers();
    let t0 = 0;
    const h = host({
      status: () => (t0 && Date.now() - t0 >= 4_900 ? new Promise((res) => setTimeout(() => res(running), 1_500)) : running),
      restart: () => ((t0 = Date.now()), { ok: true }),
    });
    const p = h.control.service('restart', {}, true);
    await vi.advanceTimersByTimeAsync(15_000);
    const r = await p;
    expect(r.ok).toBe(true);
    expect(r.startUnconfirmed).toBe(true);
  });
  it('the connection drops as the settle read answers active -> startUnconfirmed (Codex 24th)', async () => {
    vi.useFakeTimers();
    let sent = false;
    let up = true;
    const h = host(
      {
        status: () => {
          if (sent) up = false;
          return running;
        },
        restart: () => ((sent = true), { ok: true }),
      },
      { connected: () => up },
    );
    const p = h.control.service('restart', {}, true);
    await vi.advanceTimersByTimeAsync(10_000);
    const r = await p;
    expect(r.ok).toBe(true);
    expect(r.startUnconfirmed).toBe(true);
  });
  it('the host switches (clear) as the settle answer is applied, the connection stays -> startUnconfirmed at once (Codex 24th / 25th)', async () => {
    vi.useFakeTimers();
    let sent = false;
    let cleared = false;
    const hRef: { h?: ReturnType<typeof host> } = {};
    const h = (hRef.h = host(
      { status: () => running, restart: () => ((sent = true), { ok: true }) },
      {
        onSend: (d) => {
          if (sent && !cleared && d.status) {
            cleared = true;
            hRef.h!.control.clear();                                // while the settle answer is applied
          }
        },
      },
    ));
    let done = false;
    const p = h.control.service('restart', {}, true).then((r) => ((done = true), r));
    await vi.advanceTimersByTimeAsync(500);
    expect(done).toBe(true);                                        // no start check loop entered
    const r = await p;
    expect(r.ok).toBe(true);
    expect(r.startUnconfirmed).toBe(true);
  });
  it('the connection drops at the last read of the window -> startUnconfirmed (Codex 23rd)', async () => {
    vi.useFakeTimers();
    let t0 = 0;
    let up = true;
    const h = host(
      {
        status: () => {
          if (t0 && Date.now() - t0 >= 5_000) up = false; // drops while the last read answers
          return running;
        },
        restart: () => ((t0 = Date.now()), { ok: true }),
      },
      { connected: () => up },
    );
    const p = h.control.service('restart', {}, true);
    await vi.advanceTimersByTimeAsync(10_000);
    const r = await p;
    expect(r.ok).toBe(true);
    expect(r.startUnconfirmed).toBe(true);
  });
  it('a disconnect during the start check -> startUnconfirmed', async () => {
    vi.useFakeTimers();
    let up = true;
    let sent = false;
    let n = 0;
    const h = host(
      {
        status: () => {
          if (sent && ++n >= 2) up = false; // the connection drops after the first check read
          return running;
        },
        restart: () => ((sent = true), { ok: true }),
      },
      { connected: () => up },
    );
    const p = h.control.service('restart', {}, true);
    await vi.advanceTimersByTimeAsync(10_000);
    const r = await p;
    expect(r.ok).toBe(true);
    expect(r.startUnconfirmed).toBe(true);
  });
  it('a newer read fails, an older one answers later -> the error stays shown', async () => {
    let release: (v: unknown) => void = () => undefined;
    let k = 0;
    const h = host({ status: () => (k++ === 0 ? new Promise((res) => (release = res)) : fail) });
    void h.control.refreshStatus(true);                             // older (background lane), answered later
    await h.control.refreshStatus(false, true);                     // newer, fails
    expect(h.last().error).toBe('status 실패');
    release(running);
    await new Promise((res) => setTimeout(res, 20));
    expect(h.last().error).toBe('status 실패');
  });
});

describe('[2026-12-13] (Codex 29th re-review, user A) connection pinning of the watch-list save', () => {
  const wl = [{ code: '005930', name: '삼성전자' }];
  type WR = { ok: boolean; error?: string; r003Restart?: string; r003RestartError?: string };
  it('the connection changes while the save dialog is open -> the write is not sent', async () => {
    const h = host({ status: () => running, 'watchlist set': () => ({ ok: true, count: 1 }) }, { hostId: () => (ui.asked.length >= 1 ? 'ssh#2' : 'ssh#1') });
    ui.answers.push(0);
    const r = (await ui.handlers.get('ctl:watchlistSet')!({}, wl)) as WR;
    expect(r.ok).toBe(false);
    expect(r.error).toBe(SESSION_CHANGED);
    expect(h.calls.some((c) => c[0] === 'watchlist')).toBe(false);
  });
  it('the connection changes during the read after the write -> no collector restart, r003 unknown with the reason', async () => {
    let sid = 1;
    const withCollector = { ...running, collector: { running: true, missing: ['000660'] } };
    const h = host(
      { status: () => ((sid = 2), withCollector), 'watchlist set': () => ({ ok: true, count: 1 }), 'collector restart': () => ({ ok: true }), restart: () => ({ ok: true }) },
      { hostId: () => `ssh#${sid}` },
    );
    ui.answers.push(0);
    const r = (await ui.handlers.get('ctl:watchlistSet')!({}, wl)) as WR;
    expect(r.ok).toBe(true);
    expect(r.r003Restart).toBe('unknown');
    expect(r.r003RestartError).toContain('연결이 바뀌어');
    expect(h.calls.some((c) => c[0] === 'collector')).toBe(false);
    expect(h.sent('restart')).toBe(false);
    expect(ui.asked.length).toBe(1); // no restart offer
  });
  it('the read after the write fails -> r003 unknown with that read reason', async () => {
    const h = host({ status: () => fail, 'watchlist set': () => ({ ok: true, count: 1 }) });
    ui.answers.push(0);
    const r = (await ui.handlers.get('ctl:watchlistSet')!({}, wl)) as WR;
    expect(r.ok).toBe(true);
    expect(r.r003Restart).toBe('unknown');
    expect(r.r003RestartError).toContain('status 실패');
    expect(h.sent('restart')).toBe(false);
  });
});

describe('[2026-12-13] (Codex 32nd re-review) collector start / restart and prune on the decided connection', () => {
  type R = { ok: boolean; error?: string; sid?: string };
  const call = (ch: string, ...a: unknown[]) => ui.handlers.get(ch)!({}, ...a) as Promise<R>;
  it('a reconnect during the cross-host check -> the collector start is not sent', async () => {
    let sid = 1;
    const h = host({ status: () => running, 'collector start': () => ({ ok: true, started: true }) }, { hostId: () => `ssh#${sid}`, beforeStart: async () => ((sid = 2), { ok: true }) });
    const r = await call('ctl:collectorStart');
    expect(r.ok).toBe(false);
    expect(r.error).toContain('연결이 바뀌어');
    expect(h.calls.some((c) => c[0] === 'collector' && c[1] === 'start')).toBe(false);
  });
  it('the other host connection changed after its check (peerGuard) -> the collector restart is not sent', async () => {
    const h = host({ status: () => running, 'collector restart': () => ({ ok: true }) }, { hostId: () => 'ssh#1', beforeStart: async () => ({ ok: true, peerGuard: () => '라즈베리파이 연결이 바뀌어 취소했습니다 (명령 안 보냄).' }) });
    const r = await call('ctl:collectorRestart');
    expect(r.ok).toBe(false);
    expect(h.calls.some((c) => c[0] === 'collector' && c[1] === 'restart')).toBe(false);
  });
  it('save extra codes then restart: the restart only on the connection the codes were saved on', async () => {
    let sid = 1;
    const h = host({ status: () => running, 'collector extra': () => ({ ok: true, codes: ['005930'] }), 'collector restart': () => ({ ok: true }) }, { hostId: () => `ssh#${sid}` });
    const saved = await call('ctl:collectorExtra', ['005930']);
    expect(saved.ok).toBe(true);
    expect(saved.sid).toBe('ssh#1');
    sid = 2;
    const r = await call('ctl:collectorRestart', saved.sid);
    expect(r.ok).toBe(false);
    expect(h.calls.some((c) => c[0] === 'collector' && c[1] === 'restart')).toBe(false);
    sid = 1;
    expect((await call('ctl:collectorRestart', saved.sid)).ok).toBe(true);
  });
  it('prune: the delete needs the plan, its connection and the same dates', async () => {
    let sid = 1;
    let dates = ['20260101', '20260102'];
    const plan = (a: string[]) => ({ ok: true, keep_days: 60, apply: a.includes('--apply'), delete: dates.map((d) => ({ date: d, size: 1 })), free_bytes: 2, ...(a.includes('--apply') ? { removed: dates } : {}) });
    const h = host({ 'collector prune': plan }, { hostId: () => `ssh#${sid}` });
    const applied = () => h.calls.filter((c) => c.includes('--apply')).length;
    const p = await call('ctl:collectorPrune', 60, false);
    expect(p.ok).toBe(true);
    expect(p.sid).toBe('ssh#1');
    expect((await call('ctl:collectorPrune', 60, true)).error).toContain('미리보기');   // no plan
    sid = 2;
    expect((await call('ctl:collectorPrune', 60, true, { sid: p.sid, dates })).error).toContain('연결이 바뀌어');
    sid = 1;
    dates = ['20260101', '20260103'];
    expect((await call('ctl:collectorPrune', 60, true, { sid: p.sid, dates: ['20260101', '20260102'] })).error).toContain('달라져');
    expect(applied()).toBe(0);
    expect((await call('ctl:collectorPrune', 60, true, { sid: p.sid, dates: ['20260103', '20260101'] })).ok).toBe(true);
    expect(applied()).toBe(1);
  });
});

describe('[2026-12-13] (Codex 33rd re-review) ctl:role primary reads its answer under the guard', () => {
  it('the other host connection changed after the check -> not reported as primary', async () => {
    const h = host({ status: () => running, 'role get': () => ({ ok: true, role: 'primary', set: true }) }, { hostId: () => 'ssh#1', beforeStart: async () => ({ ok: true, peerGuard: () => '라즈베리파이 연결이 바뀌어 취소했습니다 (명령 안 보냄).' }) });
    const r = (await ui.handlers.get('ctl:role')!({}, 'primary')) as { ok: boolean; error?: string };
    expect(r.ok).toBe(false);
    expect(r.error).toContain('연결이 바뀌어');
    expect(h.calls.some((c) => c[0] === 'role')).toBe(false);
  });
});
