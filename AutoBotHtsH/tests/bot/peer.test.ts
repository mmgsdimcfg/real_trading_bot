/*
 * Update log
 * - [2026-12-13] type=test - (Codex 37th re-review) the connection and its status changing during the collector command -> no post-close
 *   job that tick
 * - [2026-12-13] type=test - (Codex 36th re-review) role writes without the shown sid refused (setup gives both hosts a connection id;
 *   the role tests pass the shown sid); the scheduler waiting for its status keeps its 5-min check; no post-close job after a
 *   reconnect while the collector command waited
 * - [2026-12-13] type=test - (Codex 35th re-review) the role buttons act only on the shown connection; the undo refused when only the
 *   other host reconnects; the scheduler acts only on a status read over its connection
 * - [2026-12-13] type=test - (Codex 34th re-review) peer:role writes refused when the other side changes while they wait in a queue;
 *   asked twice on a still-unknown new connection; the copy not written after the source changed during the SSH connect; the
 *   not-restarted message
 * - [2026-12-13] type=test - (Codex 33rd re-review) peer:role: the other host reconnecting in the dialog writes nothing; guardStart: this
 *   host not made primary after the other host reconnected; an asked start rechecks a reconnected other host once; the copy not
 *   written after the source changed in the other host queue; a restart answered ok but not restarted is tried again
 * - [2026-12-13] type=test - (Codex 29th re-review, user A: connection pinning) guardStart not reused on another connection of the
 *   other host; its standby write pinned to the connection its status was read on; peer:role: this host's standby write pinned to
 *   the connection the dialog was about
 * - [2026-12-13] type=test - (Codex 28th re-review) guardStart with a send guard that refuses: this host's role write is not sent
 * - [2026-12-13] type=test - (Codex 23rd re-review) peer:stop: an answer processed past the deadline (before the deadline timer ran)
 *   is not the stop's proof
 * - [2026-12-13] type=test - (Codex 22nd re-review) peer:stop: a status read still queued at the deadline is never run
 * - [2026-12-13] type=test - (Codex 20th re-review) peer:stop: a status read that never answers ends at the settle time (stopUnconfirmed)
 * - [2026-12-13] type=test - (Codex 19th re-review) peer:stop judged by the other host's status after it: an r003 outside its service
 *   left -> not ok; the status not read -> ok + stopUnconfirmed; stopped for sure -> ok
 * - [2026-12-13] type=test - (Codex 15th re-review) the post-close wait reads deps.botRunning (a status without its running field
 *   beside running values waits); without the dep botRunningOf(status)
 * - [2026-12-13] type=test - (Codex 16th re-review) guardStart: the other host's status without its running field asks (cancel stops,
 *   OK goes on without switching it to standby, the next start asks again)
 * - [2026-11-10] type=feat - The cross-host start guard (peer.ts guardStart) and the local-mode scheduler with fake r016 hosts:
 *   unreachable / failing other host -> confirmation, other host trading -> refused, primary -> standby before the start, broken
 *   local settings after the local mode was used -> confirmation (not "no local bot"), exclusive role switch, collector only on an
 *   explicit primary, watchlist copy retried until it succeeds
 */

import { beforeEach, describe, expect, it, vi } from 'vitest';

const dialogAnswer = { response: 1 }; // 1 = 취소 (cancel), 0 = OK
vi.mock('electron', () => ({
  ipcMain: { handle: vi.fn() },
  dialog: { showMessageBox: vi.fn(async () => dialogAnswer) },
}));

import { ipcMain } from 'electron';
import { R016Client } from '../../src/bot/main/control';
import { createPeer } from '../../src/bot/main/peer';
import { createScheduler } from '../../src/bot/main/scheduler';
import type { SshConnection } from '../../src/bot/main/ssh';
import type { R016Status } from '../../src/bot/shared/control';
import type { Settings } from '../../src/bot/shared/types';

type Handler = (args: string[]) => unknown;

/** fake host: answers r016 commands from `h` (JSON), records every call */
function fakeHost(h: Record<string, Handler>) {
  const calls: string[][] = [];
  const client = R016Client.local(async (args) => {
    calls.push(args);
    const fn = h[args.slice(0, 2).join(' ')] || h[args[0]];
    if (!fn) return { out: JSON.stringify({ ok: false, error: `invalid choice: ${args[0]}` }), err: '', code: 2 };
    const v = await fn(args); // [2026-12-13] a handler may answer late (a Promise)
    if (v instanceof Error) throw v;
    const o = v as { ok?: boolean };
    return { out: JSON.stringify(v), err: '', code: o.ok === false ? 3 : 0 };
  });
  return { client, calls };
}

const st = (running: boolean, role: 'primary' | 'standby' | null): R016Status =>
  ({
    generated_at: '2026-11-10T10:00:00',
    service: { available: true, active_state: running ? 'active' : 'inactive' },
    running,
    external_r003: [],
    env: {},
    dry_run: false,
    risk_profile: 'neutral',
    override_count: 0,
    override_errors: [],
    pending: {},
    pending_restart: false,
    host: role ? { platform: 'linux', hostname: 'pi', backend: 'systemd', role: { role, set: true }, runtime_root: '/r' } : undefined,
  }) as R016Status;

function setup(opts: { mode?: 'local' | 'remote'; peer: Record<string, Handler>; self?: Record<string, Handler>; sshFails?: boolean; localProblem?: string; everUsed?: boolean; sshConnected?: boolean; onConnect?: () => void; sshTargetOk?: () => boolean }) {
  const peer = fakeHost(opts.peer);
  let selfRole: { role: string; set: boolean } = { role: 'primary', set: false };
  const self = fakeHost(
    opts.self || {
      'role get': () => ({ ok: true, ...selfRole }),
      'role set': (a) => {
        selfRole = { role: a[2], set: true };
        return { ok: true, ...selfRole };
      },
    },
  );
  const mode = opts.mode || 'local';
  const ssh = { connected: opts.sshConnected ?? !opts.sshFails } as unknown as SshConnection;
  peer.client.session = () => 'pi'; // [2026-12-13] a connection id of the other host (role writes need it - Codex 36th)
  self.client.session = () => 'pc';
  const p = createPeer({
    mode: () => mode,
    ssh,
    connectSsh: async () => {
      if (opts.sshFails) throw new Error('ECONNREFUSED');
      opts.onConnect?.();
    },
    remoteConfigured: () => true,
    sshTargetOk: opts.sshTargetOk,
    localProblem: () => opts.localProblem || '',
    remoteClient: mode === 'local' ? peer.client : self.client,
    localClient: mode === 'local' ? self.client : peer.client,
    localEverUsed: () => !!opts.everUsed,
    win: () => null,
    log: () => undefined,
  });
  return { p, peer, self, selfRole: () => selfRole };
}

beforeEach(() => {
  dialogAnswer.response = 1;
});

describe('guardStart (local mode: the other host is the Raspberry Pi)', () => {
  it('Pi trading -> refused, nothing changed', async () => {
    const s = setup({ peer: { status: () => st(true, 'primary') } });
    const r = await s.p.guardStart(s.self.client);
    expect(r.ok).toBe(false);
    expect(r.error).toContain('실행 중');
    expect(s.peer.calls.some((c) => c[0] === 'role')).toBe(false);
  });
  it('Pi idle primary -> Pi standby first, then this PC explicitly primary', async () => {
    let piRole = 'primary';
    const s = setup({ peer: { status: () => st(false, piRole as 'primary'), 'role set': (a) => ((piRole = a[2]), { ok: true, role: a[2], set: true }) } });
    const r = await s.p.guardStart(s.self.client);
    expect(r.ok).toBe(true);
    expect(piRole).toBe('standby');
    expect(s.selfRole()).toEqual({ role: 'primary', set: true });
  });
  it('the start send guard refuses (connection changed): this host is not switched to primary (Codex 28th)', async () => {
    const s = setup({ peer: { status: () => st(false, 'standby') } });
    const r = await s.p.guardStart(s.self.client, () => '연결이 바뀌어 취소했습니다 (명령 안 보냄).');
    expect(r.ok).toBe(false);
    expect(r.error).toContain('연결이 바뀌어');
    expect(s.self.calls.some((c) => c[0] === 'role' && c[1] === 'set')).toBe(false);
  });
  it('Pi refuses standby (its r003 just started) -> refused', async () => {
    const s = setup({ peer: { status: () => st(false, 'primary'), 'role set': () => ({ ok: false, error: 'r003 is running on this host' }) } });
    const r = await s.p.guardStart(s.self.client);
    expect(r.ok).toBe(false);
    expect(r.error).toContain('standby');
  });
  it('SSH down -> asks; cancel = cancelled, OK = go on', async () => {
    const s = setup({ peer: {}, sshFails: true });
    expect((await s.p.guardStart(s.self.client)).cancelled).toBe(true);
    dialogAnswer.response = 0;
    expect((await s.p.guardStart(s.self.client)).ok).toBe(true);
  });
  it('status call throws (timeout / dropped link) -> asks instead of failing', async () => {
    const s = setup({ peer: { status: () => new Error('원격 명령 시간 초과 (30s)') } });
    const r = await s.p.guardStart(s.self.client);
    expect(r.cancelled).toBe(true);
  });
  it('old Pi code without role -> asks before going on', async () => {
    const s = setup({ peer: { status: () => st(false, null) } });
    expect((await s.p.guardStart(s.self.client)).cancelled).toBe(true);
    dialogAnswer.response = 0;
    expect((await s.p.guardStart(s.self.client)).ok).toBe(true);
  });
});

// [2026-12-01] (user 2026-12-01: the collector / r003 buttons waited for the other host) a clean pass is reused for 60 s
describe('guardStart reuse (GUARD_REUSE_MS)', () => {
  it('a clean pass is reused within 60 s; forgetGuard / time / an asked host check again', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(2026, 11, 1, 10, 0, 0));
    const s = setup({ peer: { status: () => st(false, 'standby') } });
    const statusCalls = () => s.peer.calls.filter((c) => c[0] === 'status').length;
    expect((await s.p.guardStart(s.self.client)).ok).toBe(true);
    expect(statusCalls()).toBe(1);
    expect((await s.p.guardStart(s.self.client)).ok).toBe(true);
    expect(statusCalls()).toBe(1); // reused: the Pi was not asked again
    s.p.forgetGuard();
    await s.p.guardStart(s.self.client);
    expect(statusCalls()).toBe(2);
    vi.setSystemTime(new Date(2026, 11, 1, 10, 1, 1)); // 61 s later
    await s.p.guardStart(s.self.client);
    expect(statusCalls()).toBe(3);
    vi.useRealTimers();
  });
  it('a pass after the user was asked (other host unknown) is never reused', async () => {
    dialogAnswer.response = 0;
    const s = setup({ peer: { status: () => st(false, null) } }); // old Pi code: asks
    expect((await s.p.guardStart(s.self.client)).ok).toBe(true);
    expect((await s.p.guardStart(s.self.client)).ok).toBe(true);
    expect(s.peer.calls.filter((c) => c[0] === 'status').length).toBe(2);
  });
  it("this host's role is read while the other host is asked (both started before either answers)", async () => {
    const order: string[] = [];
    const s = setup({
      peer: { status: () => (order.push('peer status'), st(false, 'standby')) },
      self: {
        'role get': () => (order.push('self role get'), { ok: true, role: 'primary', set: true }),
      },
    });
    expect((await s.p.guardStart(s.self.client)).ok).toBe(true);
    expect(order[0]).toBe('self role get'); // asked first, without waiting for the other host
    expect(order).toContain('self role get');
    expect(order).toContain('peer status');
    expect(s.self.calls.filter((c) => c[0] === 'role' && c[1] === 'set').length).toBe(0); // already primary: nothing written
  });
});

describe('guardStart (remote mode: the other host is this PC)', () => {
  it('local mode never used and not set up -> old behaviour (no question)', async () => {
    const s = setup({ mode: 'remote', peer: {}, localProblem: 'no venv', everUsed: false });
    expect((await s.p.guardStart(s.self.client)).ok).toBe(true);
  });
  it('local mode used before but settings broken now -> asks (a detached local r003 may still trade)', async () => {
    const s = setup({ mode: 'remote', peer: {}, localProblem: 'no venv', everUsed: true });
    expect((await s.p.guardStart(s.self.client)).cancelled).toBe(true);
  });
  it('local r003 running -> refused', async () => {
    const s = setup({ mode: 'remote', peer: { status: () => st(true, 'primary') } });
    expect((await s.p.guardStart(s.self.client)).ok).toBe(false);
  });
});

describe('peer:role primary (other host becomes primary, this host standby)', () => {
  const handlerOf = async () => {
    const { ipcMain } = await import('electron');
    const calls = (ipcMain.handle as unknown as { mock: { calls: [string, (...a: unknown[]) => Promise<unknown>][] } }).mock.calls;
    return calls.filter((c) => c[0] === 'peer:role').pop()![1];
  };
  it('this host goes standby first; a lost answer with the other host primary keeps it that way', async () => {
    dialogAnswer.response = 0;
    let piRole = 'standby';
    let lose = true;
    const s = setup({
      peer: {
        'role set': (a) => {
          piRole = a[2];
          if (lose) return new Error('SSH 연결이 끊어졌습니다');
          return { ok: true, role: a[2], set: true };
        },
        'role get': () => ({ ok: true, role: piRole, set: true }),
      },
    });
    const h = await handlerOf();
    const r = (await h({}, 'primary', s.peer.client.sessionId())) as { ok: boolean };
    expect(r.ok).toBe(true);
    expect(piRole).toBe('primary');
    expect(s.selfRole().role).toBe('standby'); // never two primaries
    lose = false;
  });
  it('other host unreachable after this one went standby -> stays standby, reports it', async () => {
    dialogAnswer.response = 0;
    const s = setup({ peer: { 'role set': () => new Error('timeout'), 'role get': () => new Error('timeout') } });
    const h = await handlerOf();
    const r = (await h({}, 'primary', s.peer.client.sessionId())) as { ok: boolean; error?: string };
    expect(r.ok).toBe(false);
    expect(r.error).toContain('standby');
    expect(s.selfRole().role).toBe('standby');
  });
});

describe('local-mode scheduler', () => {
  it('copies the watchlist of a job that finished after midnight', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(2026, 10, 11, 0, 30));
    const meta: { lastPostcloseYmd?: string; lastPostcloseSyncYmd?: string } = { lastPostcloseYmd: '20261110' };
    const h = fakeHost({ 'job list': () => ({ ok: true, running: null, jobs: [{ name: 'postclose', last: { state: 'done', args: { date: '20261110' } } }] }) });
    const sync = vi.fn(async () => ({ ok: true, count: 3 }));
    const sc = createScheduler({
      active: () => true,
      settings: () => ({ autoCollector: false, autoPostclose: false, postcloseTime: '20:10', syncWatchlistToPeer: true }) as Settings,
      client: () => h.client,
      status: () => null,
      meta: () => meta,
      setMeta: (p) => Object.assign(meta, p),
      syncToPeer: sync,
      send: () => undefined,
    });
    await sc.tick();
    expect(sync).toHaveBeenCalledTimes(1);
    expect(meta.lastPostcloseSyncYmd).toBe('20261110');
    vi.useRealTimers();
  });

  const settings = { autoCollector: true, autoPostclose: false, postcloseTime: '20:10', postcloseEdgeAi: false, syncWatchlistToPeer: true } as Settings;

  it('starts the tick collector only on an explicitly primary host', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(2026, 10, 10, 9, 0));
    const h = fakeHost({ 'collector start': () => ({ ok: true, started: true, pid: 7 }) });
    let status: R016Status | null = st(false, null);
    const sc = createScheduler({
      active: () => true,
      settings: () => settings,
      client: () => h.client,
      status: () => status,
      meta: () => ({}),
      setMeta: () => undefined,
      syncToPeer: async () => ({ ok: true }),
      send: () => undefined,
    });
    await sc.tick();
    expect(h.calls.length).toBe(0); // no role file = not proof that the Pi stopped collecting
    expect(sc.state().lastCollectorMsg).toContain('primary');
    status = { ...st(false, null), host: { platform: 'windows', hostname: 'pc', backend: 'process', role: { role: 'primary', set: true }, runtime_root: 'x' } };
    vi.setSystemTime(new Date(2026, 10, 10, 9, 6));
    await sc.tick();
    expect(h.calls).toEqual([['collector', 'start']]);
    vi.useRealTimers();
  });

  it('watchlist copy to the Pi is retried until it succeeds', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(2026, 10, 10, 21, 0));
    const meta: { lastPostcloseYmd?: string; lastPostcloseSyncYmd?: string } = { lastPostcloseYmd: '20261110' };
    const h = fakeHost({ 'job list': () => ({ ok: true, running: null, jobs: [{ name: 'postclose', last: { state: 'done', args: { date: '20261110' } } }] }) });
    let ok = false;
    const sync = vi.fn(async () => (ok ? { ok: true, count: 5 } : { ok: false, error: 'SSH down' }));
    const sc = createScheduler({
      active: () => true,
      settings: () => ({ ...settings, autoCollector: false }),
      client: () => h.client,
      status: () => null,
      meta: () => meta,
      setMeta: (p) => Object.assign(meta, p),
      syncToPeer: sync,
      send: () => undefined,
    });
    await sc.tick();
    expect(sync).toHaveBeenCalledTimes(1);
    expect(meta.lastPostcloseSyncYmd).toBeUndefined();
    await sc.tick(); // within 10 min: no retry yet
    expect(sync).toHaveBeenCalledTimes(1);
    vi.setSystemTime(new Date(2026, 10, 10, 21, 11));
    ok = true;
    await sc.tick();
    expect(sync).toHaveBeenCalledTimes(2);
    expect(meta.lastPostcloseSyncYmd).toBe('20261110');
    vi.useRealTimers();
  });
});

describe('[2026-12-13] scheduler post-close wait (Codex 15th re-review)', () => {
  it('waits while the bot runs as the screens read it (deps.botRunning), not status.running alone', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(2026, 10, 10, 20, 15)); // Tue, after 20:10
    const h = fakeHost({ 'job start': () => ({ ok: true }) });
    let run: boolean | null = true;
    const noField = { ...st(true, 'primary') } as Partial<R016Status>;
    delete noField.running; // a status without its running field (the running values say the bot runs)
    const sc = createScheduler({
      active: () => true,
      settings: () => ({ autoCollector: false, autoPostclose: true, postcloseTime: '20:10', postcloseEdgeAi: false, syncWatchlistToPeer: false }) as Settings,
      client: () => h.client,
      status: () => noField as R016Status,
      botRunning: () => run,
      meta: () => ({}),
      setMeta: () => undefined,
      syncToPeer: async () => ({ ok: true }),
      send: () => undefined,
    });
    await sc.tick();
    expect(h.calls.filter((c) => c[0] === 'job' && c[1] === 'start')).toEqual([]);
    expect(sc.state().lastPostcloseMsg).toContain('r003 실행 중');
    run = false;
    vi.setSystemTime(new Date(2026, 10, 10, 20, 16));
    await sc.tick();
    expect(h.calls.filter((c) => c[0] === 'job' && c[1] === 'start').length).toBe(1);
    vi.useRealTimers();
  });
  it('without deps.botRunning: botRunningOf(status) - status.running true waits as before', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(2026, 10, 10, 20, 15));
    const h = fakeHost({ 'job start': () => ({ ok: true }) });
    const sc = createScheduler({
      active: () => true,
      settings: () => ({ autoCollector: false, autoPostclose: true, postcloseTime: '20:10', postcloseEdgeAi: false, syncWatchlistToPeer: false }) as Settings,
      client: () => h.client,
      status: () => st(true, 'primary'),
      meta: () => ({}),
      setMeta: () => undefined,
      syncToPeer: async () => ({ ok: true }),
      send: () => undefined,
    });
    await sc.tick();
    expect(h.calls.filter((c) => c[0] === 'job' && c[1] === 'start')).toEqual([]);
    vi.useRealTimers();
  });
});

describe('[2026-12-13] guardStart: the other host status without its running field (Codex 16th re-review)', () => {
  it('asks; cancel = cancelled, OK = go on without touching the other host, and the next start asks again', async () => {
    const noField = { ...st(false, 'primary') } as Partial<R016Status>;
    delete noField.running;
    const s = setup({ peer: { status: () => noField, 'role set': () => ({ ok: true, role: 'standby', set: true }) } });
    expect((await s.p.guardStart(s.self.client)).cancelled).toBe(true);
    dialogAnswer.response = 0;
    expect((await s.p.guardStart(s.self.client)).ok).toBe(true);
    expect(s.peer.calls.some((c) => c[0] === 'role')).toBe(false);
    dialogAnswer.response = 1;
    expect((await s.p.guardStart(s.self.client)).cancelled).toBe(true);   // an answer to a question is not kept
  });
});

describe('[2026-12-13] peer:stop judges the stop by the other host status after it (Codex 19th re-review)', () => {
  const peerStop = () => {
    const calls = (ipcMain.handle as unknown as { mock: { calls: [string, (...a: unknown[]) => Promise<unknown>][] } }).mock.calls;
    return calls.filter((c) => c[0] === 'peer:stop').at(-1)![1];
  };
  const down = { ...st(false, 'primary'), service: { available: true, active_state: 'inactive' } } as R016Status;
  it('an r003 outside its service is left -> not ok, "아직 실행 중"', async () => {
    setup({ peer: { stop: () => ({ ok: true }), status: () => ({ ...down, external_r003: [{ pid: 9 }] }) } });
    dialogAnswer.response = 0;
    const r = (await peerStop()({})) as { ok: boolean; error?: string };
    expect(r.ok).toBe(false);
    expect(r.error).toContain('서비스 밖 r003 1개');
  });
  it('the status after the stop is not read -> ok with stopUnconfirmed; stopped for sure -> ok', async () => {
    setup({ peer: { stop: () => ({ ok: true }), status: () => new Error('timeout') } });
    dialogAnswer.response = 0;
    expect(await peerStop()({})).toMatchObject({ ok: true, stopUnconfirmed: true });
    setup({ peer: { stop: () => ({ ok: true }), status: () => down } });
    dialogAnswer.response = 0;
    const r = (await peerStop()({})) as { ok: boolean; stopUnconfirmed?: boolean };
    expect(r.ok).toBe(true);
    expect(r.stopUnconfirmed).toBeUndefined();
  });
  it('deactivating first, then inactive -> read again, ok and confirmed stopped (Codex 20th)', async () => {
    vi.useFakeTimers();
    try {
      let reads = 0;
      setup({ peer: { stop: () => ({ ok: true }), status: () => (++reads === 1 ? { ...down, service: { available: true, active_state: 'deactivating' } } : down) } });
      dialogAnswer.response = 0;
      let done: unknown;
      void peerStop()({}).then((r) => (done = r));
      await vi.advanceTimersByTimeAsync(1_500);
      expect(done).toEqual(expect.objectContaining({ ok: true }));
      expect((done as { stopUnconfirmed?: boolean }).stopUnconfirmed).toBeUndefined();
      expect(reads).toBe(2);
    } finally {
      vi.useRealTimers();
    }
  });
  it('a status answer processed past the deadline, before its timer ran, is not used (Codex 23rd)', async () => {
    vi.useFakeTimers();
    try {
      setup({
        peer: {
          stop: () => ({ ok: true }),
          status: () => {
            vi.setSystemTime(Date.now() + 31_000); // the answer comes back after the deadline; no timer has fired yet
            return down;
          },
        },
      });
      dialogAnswer.response = 0;
      const r = (await peerStop()({})) as { ok: boolean; stopUnconfirmed?: boolean };
      expect(r).toMatchObject({ ok: true, stopUnconfirmed: true });
    } finally {
      vi.useRealTimers();
    }
  });
  it('the control queue of the other host blocked past the deadline: the status read queued behind it is never run (Codex 22nd)', async () => {
    vi.useFakeTimers();
    try {
      const s = setup({ peer: { stop: () => ({ ok: true }), status: () => down, doctor: () => new Promise((res) => setTimeout(() => res({ ok: true }), 40_000)) } });
      const orig = s.peer.client.run.bind(s.peer.client);
      let blocked = false;
      s.peer.client.run = ((args: string[], o?: object) => {
        if (args[0] === 'stop' && !blocked) {
          blocked = true;
          const r = orig(args, o);
          void orig(['doctor']);                                     // queued right behind the stop: holds the lane 40 s
          return r;
        }
        return orig(args, o);
      }) as typeof s.peer.client.run;
      dialogAnswer.response = 0;
      let done: unknown;
      void peerStop()({}).then((r) => (done = r));
      await vi.advanceTimersByTimeAsync(31_000);
      expect(done).toMatchObject({ ok: true, stopUnconfirmed: true });
      await vi.advanceTimersByTimeAsync(15_000);
      expect(s.peer.calls.some((c) => c[0] === 'status')).toBe(false);
    } finally {
      vi.useRealTimers();
    }
  });
  it('a status read that never answers: the result comes at the settle time (30 s) - stopUnconfirmed, not a hang (Codex 20th)', async () => {
    vi.useFakeTimers();
    try {
      let reads = 0;
      setup({ peer: { stop: () => ({ ok: true }), status: () => (++reads === 1 ? { ...down, service: { available: true, active_state: 'deactivating' } } : new Promise(() => undefined)) } });
      dialogAnswer.response = 0;
      let done: unknown;
      void peerStop()({}).then((r) => (done = r));
      await vi.advanceTimersByTimeAsync(29_000);
      expect(done).toBeUndefined();
      await vi.advanceTimersByTimeAsync(2_000);
      expect(done).toMatchObject({ ok: true, stopUnconfirmed: true });
      expect(reads).toBe(2);
    } finally {
      vi.useRealTimers();
    }
  });
});

describe('[2026-12-13] connection pinning (Codex 29th re-review, user A)', () => {
  it('a passed check is not reused on another connection of the other host', async () => {
    const s = setup({ peer: { status: () => st(false, 'standby') } });
    let n = 1;
    s.peer.client.session = () => `pi#${n}`;
    const statusCalls = () => s.peer.calls.filter((c) => c[0] === 'status').length;
    expect((await s.p.guardStart(s.self.client)).ok).toBe(true);
    expect((await s.p.guardStart(s.self.client)).ok).toBe(true);
    expect(statusCalls()).toBe(1); // reused on the same connection
    n = 2; // reconnected
    expect((await s.p.guardStart(s.self.client)).ok).toBe(true);
    expect(statusCalls()).toBe(2);
  });
  it('the other host reconnects during its status read: the standby write is not sent there, the start is refused', async () => {
    let n = 1;
    let roleSets = 0;
    const s = setup({
      peer: {
        status: () => ((n = 2), st(false, 'primary')), // read on pi#1, answered as pi#2 took over
        'role set': () => (roleSets++, { ok: true, role: 'standby', set: true }),
      },
    });
    s.peer.client.session = () => `pi#${n}`;
    const r = await s.p.guardStart(s.self.client);
    expect(r.ok).toBe(false);
    expect(roleSets).toBe(0);
    expect(s.self.calls.filter((c) => c[0] === 'role' && c[1] === 'set').length).toBe(0); // this host not made primary either
  });
  it('peer:role primary: this host reconnects while the dialog is open -> its standby write is not sent, nothing switched', async () => {
    const { ipcMain, dialog } = await import('electron');
    let n = 1;
    let piRole = 'standby';
    const s = setup({ peer: { 'role set': (a) => ((piRole = a[2]), { ok: true, role: a[2], set: true }), 'role get': () => ({ ok: true, role: piRole, set: true }) } });
    s.self.client.session = () => `pc#${n}`;
    (dialog.showMessageBox as unknown as { mockImplementationOnce: (f: () => Promise<unknown>) => void }).mockImplementationOnce(async () => ((n = 2), { response: 0 }));
    const calls = (ipcMain.handle as unknown as { mock: { calls: [string, (...a: unknown[]) => Promise<unknown>][] } }).mock.calls;
    const h = calls.filter((c) => c[0] === 'peer:role').pop()![1];
    const r = (await h({}, 'primary', s.peer.client.sessionId())) as { ok: boolean; error?: string };
    expect(r.ok).toBe(false);
    expect(r.error).toContain('연결이 바뀌어');
    expect(s.selfRole().set).toBe(false); // this host's role file untouched
    expect(piRole).toBe('standby');       // the other host not made primary
  });
});

describe('[2026-12-13] connection pinning, the other host and the scheduler (Codex 32nd re-review)', () => {
  const roleHandler = async () => {
    const { ipcMain } = await import('electron');
    const calls = (ipcMain.handle as unknown as { mock: { calls: [string, (...a: unknown[]) => Promise<unknown>][] } }).mock.calls;
    return calls.filter((c) => c[0] === 'peer:role').pop()![1];
  };
  it('the other host (standby, not trading) reconnects during its status read: no start on that answer', async () => {
    let n = 1;
    const s = setup({ peer: { status: () => ((n = 2), st(false, 'standby')) } });
    s.peer.client.session = () => `pi#${n}`;
    const r = await s.p.guardStart(s.self.client);
    expect(r.ok).toBe(false);
    expect(r.error).toContain('연결이 바뀌어');
    expect(s.self.calls.filter((c) => c[0] === 'role' && c[1] === 'set').length).toBe(0);
  });
  it('a pass gives the start a peer guard: it refuses once the other host connection changed (also on a reused pass)', async () => {
    let n = 1;
    const s = setup({ peer: { status: () => st(false, 'standby') } });
    s.peer.client.session = () => `pi#${n}`;
    const r = await s.p.guardStart(s.self.client);
    expect(r.ok).toBe(true);
    expect(r.peerGuard?.()).toBeNull();
    const again = await s.p.guardStart(s.self.client); // reused
    expect(again.peerGuard?.()).toBeNull();
    n = 2;
    expect(r.peerGuard?.()).toContain('연결이 바뀌어');
    expect(again.peerGuard?.()).toContain('연결이 바뀌어');
  });
  it('peer:role primary: the other host reconnects during this host standby write -> its primary write is not sent there', async () => {
    dialogAnswer.response = 0;
    let n = 1;
    let piRole = 'standby';
    const s = setup({
      peer: { 'role set': (a) => ((piRole = a[2]), { ok: true, role: a[2], set: true }), 'role get': () => ({ ok: true, role: piRole, set: true }) },
      self: { 'role set': () => ((n = 2), { ok: true, role: 'standby', set: true }), 'role get': () => ({ ok: true, role: 'standby', set: true }) },
    });
    s.peer.client.session = () => `pi#${n}`;
    const r = (await (await roleHandler())({}, 'primary', s.peer.client.sessionId())) as { ok: boolean; error?: string };
    expect(r.ok).toBe(false);
    expect(piRole).toBe('standby');
    expect(s.peer.calls.some((c) => c[0] === 'role' && c[1] === 'set')).toBe(false);
  });
  it('peer:role primary: the other host refused and the undo on this host failed -> both reported', async () => {
    dialogAnswer.response = 0;
    let k = 0;
    const s = setup({
      peer: { 'role set': () => ({ ok: false, error: 'refused there' }), 'role get': () => ({ ok: true, role: 'standby', set: true }) },
      self: { 'role set': (a) => (++k === 1 ? { ok: true, role: a[2], set: true } : { ok: false, error: 'undo failed' }) },
    });
    const r = (await (await roleHandler())({}, 'primary', s.peer.client.sessionId())) as { ok: boolean; error?: string };
    expect(r.ok).toBe(false);
    expect(r.error).toContain('되돌리지도 못했습니다');
    expect(r.error).toContain('undo failed');
  });
  it('syncWatchlist: this host connection is not the one decided on -> nothing read or copied', async () => {
    const s = setup({ peer: { 'watchlist set': () => ({ ok: true, count: 1 }) }, self: { 'watchlist get': () => ({ ok: true, codes: [{ code: '005930', name: 'a' }] }) } });
    s.self.client.session = () => 'pc#2';
    const r = await s.p.syncWatchlist({ src: 'pc#1' });
    expect(r.ok).toBe(false);
    expect(s.peer.calls.length).toBe(0);
    expect((await s.p.syncWatchlist({ src: 'pc#2' })).ok).toBe(true);
  });
  it('scheduler: the run mode / connection changes while the job list is read -> no copy', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(2026, 10, 11, 0, 30));
    const meta: { lastPostcloseYmd?: string; lastPostcloseSyncYmd?: string } = { lastPostcloseYmd: '20261110' };
    let n = 1;
    const h = fakeHost({ 'job list': () => ((n = 2), { ok: true, running: null, jobs: [{ name: 'postclose', last: { state: 'done', args: { date: '20261110' } } }] }) });
    h.client.session = () => `local#${n}`;
    const sync = vi.fn(async () => ({ ok: true, count: 3 }));
    const sc = createScheduler({
      active: () => true,
      settings: () => ({ autoCollector: false, autoPostclose: false, postcloseTime: '20:10', syncWatchlistToPeer: true }) as Settings,
      client: () => h.client,
      status: () => null,
      meta: () => meta,
      setMeta: (p) => Object.assign(meta, p),
      syncToPeer: sync,
      send: () => undefined,
    });
    await sc.tick();
    expect(sync).not.toHaveBeenCalled();
    expect(meta.lastPostcloseSyncYmd).toBeUndefined();
    vi.useRealTimers();
  });
  it('scheduler: a missed-codes restart that did not run is tried again; one that ran is not repeated', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(2026, 10, 10, 10, 0));
    let fail = true;
    const h = fakeHost({ 'collector restart': () => (fail ? { ok: false, error: 'x' } : { ok: true, restarted: true, pid: 9 }) });
    const status = { ...st(false, null), collector: { running: true, missing: ['000660'] }, host: { platform: 'windows', hostname: 'pc', backend: 'process', role: { role: 'primary', set: true }, runtime_root: 'x' } } as unknown as R016Status;
    const sc = createScheduler({
      active: () => true,
      settings: () => ({ autoCollector: true, autoPostclose: false, postcloseTime: '20:10', syncWatchlistToPeer: false }) as Settings,
      client: () => h.client,
      status: () => status,
      meta: () => ({}),
      setMeta: () => undefined,
      syncToPeer: async () => ({ ok: true }),
      send: () => undefined,
    });
    const restarts = () => h.calls.filter((c) => c[0] === 'collector' && c[1] === 'restart').length;
    await sc.tick();
    expect(restarts()).toBe(1);
    fail = false;
    vi.setSystemTime(new Date(2026, 10, 10, 10, 6));
    await sc.tick();
    expect(restarts()).toBe(2); // the failed one is tried again
    vi.setSystemTime(new Date(2026, 10, 10, 10, 12));
    await sc.tick();
    expect(restarts()).toBe(2); // the one that ran is not repeated for the same missing codes
    vi.useRealTimers();
  });
});

describe('[2026-12-13] (Codex 33rd re-review) both connections through the role writes and the copy', () => {
  const roleHandler = async () => {
    const { ipcMain } = await import('electron');
    const calls = (ipcMain.handle as unknown as { mock: { calls: [string, (...a: unknown[]) => Promise<unknown>][] } }).mock.calls;
    return calls.filter((c) => c[0] === 'peer:role').pop()![1];
  };
  it('peer:role primary: the other host reconnects while the dialog is open -> nothing written on either host', async () => {
    const { dialog } = await import('electron');
    let n = 1;
    const s = setup({ peer: { 'role set': () => ({ ok: true, role: 'primary', set: true }), 'role get': () => ({ ok: true, role: 'standby', set: true }) } });
    s.peer.client.session = () => `pi#${n}`;
    (dialog.showMessageBox as unknown as { mockImplementationOnce: (f: () => Promise<unknown>) => void }).mockImplementationOnce(async () => ((n = 2), { response: 0 }));
    const r = (await (await roleHandler())({}, 'primary', s.peer.client.sessionId())) as { ok: boolean; error?: string };
    expect(r.ok).toBe(false);
    expect(r.error).toContain('연결이 바뀌어');
    expect(s.selfRole().set).toBe(false);
    expect(s.peer.calls.some((c) => c[0] === 'role' && c[1] === 'set')).toBe(false);
  });
  it("guardStart: the other host reconnects while this host's role is read -> this host is not made primary", async () => {
    let n = 1;
    const s = setup({
      peer: { status: () => st(false, 'standby') },
      self: {
        'role get': () => new Promise((res) => setTimeout(() => ((n = 2), res({ ok: true, role: 'standby', set: true })), 10)),
        'role set': () => ({ ok: true, role: 'primary', set: true }),
      },
    });
    s.peer.client.session = () => `pi#${n}`;
    const r = await s.p.guardStart(s.self.client);
    expect(r.ok).toBe(false);
    expect(s.self.calls.some((c) => c[0] === 'role' && c[1] === 'set')).toBe(false);
  });
  it('guardStart asked (other host unknown) and it reconnects in the dialog -> checked once more, not refused', async () => {
    const { dialog } = await import('electron');
    let n = 1;
    let k = 0;
    const s = setup({ peer: { status: () => (++k === 1 ? { ok: false, error: 'timeout' } : st(false, 'standby')) } });
    s.peer.client.session = () => `pi#${n}`;
    (dialog.showMessageBox as unknown as { mockImplementationOnce: (f: () => Promise<unknown>) => void }).mockImplementationOnce(async () => ((n = 2), { response: 0 }));
    const r = await s.p.guardStart(s.self.client);
    expect(r.ok).toBe(true);
    expect(k).toBe(2);
    expect(r.peerGuard?.()).toBeNull(); // about the new connection
  });
  it('syncWatchlist: this host changes while the copy waits in the other host queue -> not written there', async () => {
    let release: (() => void) | null = null;
    let me = 'pc#1';
    const s = setup({
      peer: { history: () => new Promise((res) => (release = () => ((me = 'pc#2'), res({ ok: true })))), 'watchlist set': () => ({ ok: true, count: 1 }) },
      self: { 'watchlist get': () => ({ ok: true, codes: [{ code: '005930', name: 'a' }] }) },
    });
    s.self.client.session = () => me;
    const busy = s.peer.client.run(['history']);
    const p = s.p.syncWatchlist({ src: 'pc#1' });
    await new Promise((r) => setTimeout(r, 5));
    release!();
    await busy;
    const r = await p;
    expect(r.ok).toBe(false);
    expect(s.peer.calls.some((c) => c[0] === 'watchlist')).toBe(false);
  });
  it('scheduler: a restart answered ok but not restarted (old g011 did not exit) is tried again', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(2026, 10, 10, 10, 0));
    const h = fakeHost({ 'collector restart': () => ({ ok: true, signalled: [1], restarted: false, note: 'did not exit' }) });
    const status = { ...st(false, null), collector: { running: true, missing: ['000660'] }, host: { platform: 'windows', hostname: 'pc', backend: 'process', role: { role: 'primary', set: true }, runtime_root: 'x' } } as unknown as R016Status;
    const sc = createScheduler({
      active: () => true,
      settings: () => ({ autoCollector: true, autoPostclose: false, postcloseTime: '20:10', syncWatchlistToPeer: false }) as Settings,
      client: () => h.client,
      status: () => status,
      meta: () => ({}),
      setMeta: () => undefined,
      syncToPeer: async () => ({ ok: true }),
      send: () => undefined,
    });
    await sc.tick();
    expect(sc.state().lastCollectorMsg).toContain('재시작 안 됨 - did not exit'); // (Codex 34th) not shown as a restart
    vi.setSystemTime(new Date(2026, 10, 10, 10, 6));
    await sc.tick();
    expect(h.calls.filter((c) => c[0] === 'collector' && c[1] === 'restart').length).toBe(2);
    vi.useRealTimers();
  });
});

describe('[2026-12-13] (Codex 34th re-review) each role write checks both connections when it leaves its queue', () => {
  const roleHandler = async () => {
    const { ipcMain } = await import('electron');
    const calls = (ipcMain.handle as unknown as { mock: { calls: [string, (...a: unknown[]) => Promise<unknown>][] } }).mock.calls;
    return calls.filter((c) => c[0] === 'peer:role').pop()![1];
  };
  it("this host changes while the other host's primary write waits -> not sent; the undo is refused too and reported", async () => {
    dialogAnswer.response = 0;
    let me = 'pc#1';
    let release: (() => void) | null = null;
    let piRole = 'standby';
    const s = setup({
      peer: {
        history: () => new Promise((res) => (release = () => ((me = 'pc#2'), res({ ok: true })))),
        'role set': (a) => ((piRole = a[2]), { ok: true, role: a[2], set: true }),
        'role get': () => ({ ok: true, role: piRole, set: true }),
      },
    });
    s.self.client.session = () => me;
    const busy = s.peer.client.run(['history']); // the other host's queue is busy when its write comes
    const p = (await roleHandler())({}, 'primary', s.peer.client.sessionId()) as Promise<{ ok: boolean; error?: string }>;
    await new Promise((r) => setTimeout(r, 5));
    release!();
    await busy;
    const r = await p;
    expect(r.ok).toBe(false);
    expect(piRole).toBe('standby');                      // the other host was not made primary
    expect(s.selfRole().role).toBe('standby');           // this host was, and the undo could not be sent
    expect(r.error).toContain('되돌리지도 못했습니다');
  });
  it('asked twice when the other host is still unknown on its new connection (the second question is about it)', async () => {
    const { dialog } = await import('electron');
    let n = 1;
    const s = setup({ peer: { status: () => ({ ok: false, error: 'timeout' }) } });
    s.peer.client.session = () => `pi#${n}`;
    const box = dialog.showMessageBox as unknown as { mockImplementationOnce: (f: () => Promise<unknown>) => void };
    box.mockImplementationOnce(async () => ((n = 2), { response: 0 }));
    box.mockImplementationOnce(async () => ({ response: 0 }));
    const r = await s.p.guardStart(s.self.client);
    expect(r.ok).toBe(true);
    expect(s.peer.calls.filter((c) => c[0] === 'status').length).toBe(2);
    expect(r.peerGuard?.()).toBeNull();
  });
  it('syncWatchlist: this host changes while the other host is being connected -> not written there', async () => {
    let me = 'pc#1';
    const s = setup({
      sshConnected: false,
      onConnect: () => (me = 'pc#2'),
      peer: { 'watchlist set': () => ({ ok: true, count: 1 }) },
      self: { 'watchlist get': () => ({ ok: true, codes: [{ code: '005930', name: 'a' }] }) },
    });
    s.self.client.session = () => me;
    const r = await s.p.syncWatchlist({ src: 'pc#1' });
    expect(r.ok).toBe(false);
    expect(s.peer.calls.length).toBe(0);
  });
});

describe('[2026-12-13] (Codex 35th re-review) role buttons on the shown connection, the undo, the scheduler status connection', () => {
  const roleHandler = async () => {
    const { ipcMain } = await import('electron');
    const calls = (ipcMain.handle as unknown as { mock: { calls: [string, (...a: unknown[]) => Promise<unknown>][] } }).mock.calls;
    return calls.filter((c) => c[0] === 'peer:role').pop()![1];
  };
  it('standby button: written only on the connection the shown status was read on', async () => {
    let piRole = 'primary';
    const s = setup({ peer: { 'role set': (a) => ((piRole = a[2]), { ok: true, role: a[2], set: true }) } });
    s.peer.client.session = () => 'pi#2';
    const h = await roleHandler();
    const r = (await h({}, 'standby', 'pi#1')) as { ok: boolean; error?: string };
    expect(r.ok).toBe(false);
    expect(piRole).toBe('primary');
    expect(((await h({}, 'standby', 'pi#2')) as { ok: boolean }).ok).toBe(true);
    expect(piRole).toBe('standby');
  });
  it('primary button: refused before the dialog when the other host is no longer on the shown connection', async () => {
    const { dialog } = await import('electron');
    const box = dialog.showMessageBox as unknown as { mock: { calls: unknown[] } };
    const before = box.mock.calls.length;
    const s = setup({ peer: { 'role set': () => ({ ok: true, role: 'primary', set: true }) } });
    s.peer.client.session = () => 'pi#2';
    const r = (await (await roleHandler())({}, 'primary', 'pi#1')) as { ok: boolean; error?: string };
    expect(r.ok).toBe(false);
    expect(r.error).toContain('연결이 바뀌었습니다');
    expect(box.mock.calls.length).toBe(before);
    expect(s.selfRole().set).toBe(false);
  });
  it('the undo waits in this host queue while only the other host reconnects -> not sent (both-connection guard)', async () => {
    dialogAnswer.response = 0;
    let n = 1;
    const ref: { s?: ReturnType<typeof setup> } = {};
    let selfSets = 0;
    const s = (ref.s = setup({
      peer: {
        'role set': () => ({ ok: false, error: 'refused there' }),
        'role get': () => {
          void ref.s!.self.client.run(['history']); // this host's queue busy when the undo comes
          return { ok: true, role: 'standby', set: true };
        },
      },
      self: {
        history: () => new Promise((res) => setTimeout(() => ((n = 2), res({ ok: true })), 5)),
        'role set': (a) => (selfSets++, { ok: true, role: a[2], set: true }),
      },
    }));
    s.peer.client.session = () => `pi#${n}`;
    s.self.client.session = () => 'pc#1'; // this host never changes
    const r = (await (await roleHandler())({}, 'primary', s.peer.client.sessionId())) as { ok: boolean; error?: string };
    expect(r.ok).toBe(false);
    expect(selfSets).toBe(1); // the standby write only - the undo (primary) was not sent
    expect(r.error).toContain('되돌리지도 못했습니다');
  });
  it('scheduler: a status read over another connection starts no collector restart and no post-close job', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(2026, 10, 10, 10, 0));
    const h = fakeHost({ 'collector restart': () => ({ ok: true, restarted: true, pid: 9 }), 'job start': () => ({ ok: true }) });
    h.client.session = () => 'local#B';
    const status = { ...st(false, null), collector: { running: true, missing: ['000660'] }, host: { platform: 'windows', hostname: 'pc', backend: 'process', role: { role: 'primary', set: true }, runtime_root: 'x' } } as unknown as R016Status;
    let statusSid = 'local#A';
    const sc = createScheduler({
      active: () => true,
      settings: () => ({ autoCollector: true, autoPostclose: true, postcloseTime: '09:00', syncWatchlistToPeer: false }) as Settings,
      client: () => h.client,
      status: () => status,
      statusSid: () => statusSid,
      meta: () => ({}),
      setMeta: () => undefined,
      syncToPeer: async () => ({ ok: true }),
      send: () => undefined,
    });
    await sc.tick();
    expect(h.calls.length).toBe(0);
    expect(sc.state().lastCollectorMsg).toContain('상태를 아직 읽지 않음');
    statusSid = 'local#B';
    vi.setSystemTime(new Date(2026, 10, 10, 10, 6));
    await sc.tick();
    expect(h.calls.some((c) => c[0] === 'collector' && c[1] === 'restart')).toBe(true);
    vi.useRealTimers();
  });
});

describe('[2026-12-13] (Codex 36th re-review) role writes need the shown sid; the scheduler waits without losing its check', () => {
  const roleHandler = async () => {
    const { ipcMain } = await import('electron');
    const calls = (ipcMain.handle as unknown as { mock: { calls: [string, (...a: unknown[]) => Promise<unknown>][] } }).mock.calls;
    return calls.filter((c) => c[0] === 'peer:role').pop()![1];
  };
  it('a role write without a sid (or an empty one) is refused; the role read needs none', async () => {
    let sets = 0;
    const s = setup({ peer: { 'role set': () => (sets++, { ok: true, role: 'standby', set: true }), 'role get': () => ({ ok: true, role: 'primary', set: true }) } });
    const h = await roleHandler();
    for (const a of [['standby'], ['standby', ''], ['primary'], ['primary', '']]) {
      const r = (await h({}, ...a)) as { ok: boolean; error?: string };
      expect(r.ok).toBe(false);
      expect(r.error).toContain('먼저 확인');
    }
    expect(sets).toBe(0);
    expect(s.selfRole().set).toBe(false);
    expect(((await h({})) as { ok: boolean }).ok).toBe(true);
  });
  it('scheduler: a tick waiting for this connection status does not use up the 5-min check - the next minute acts', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(2026, 10, 10, 10, 0));
    const h = fakeHost({ 'collector start': () => ({ ok: true, started: true, pid: 3 }) });
    h.client.session = () => 'local#A';
    const status = { ...st(false, null), host: { platform: 'windows', hostname: 'pc', backend: 'process', role: { role: 'primary', set: true }, runtime_root: 'x' } } as unknown as R016Status;
    let statusSid = '';
    const sc = createScheduler({
      active: () => true,
      settings: () => ({ autoCollector: true, autoPostclose: false, postcloseTime: '20:10', syncWatchlistToPeer: false }) as Settings,
      client: () => h.client,
      status: () => status,
      statusSid: () => statusSid,
      meta: () => ({}),
      setMeta: () => undefined,
      syncToPeer: async () => ({ ok: true }),
      send: () => undefined,
    });
    await sc.tick();
    expect(h.calls.length).toBe(0);
    statusSid = 'local#A'; // the first status of this connection arrives
    vi.setSystemTime(new Date(2026, 10, 10, 10, 1));
    await sc.tick();
    expect(h.calls).toEqual([['collector', 'start']]);
    vi.useRealTimers();
  });
  it('scheduler: a reconnect (clear) while the collector command waits -> no post-close job on the old status', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(2026, 10, 10, 15, 40));
    let statusSid = 'local#A';
    const h = fakeHost({ 'collector start': () => ((statusSid = ''), { ok: true, started: true, pid: 3 }), 'job start': () => ({ ok: true }) });
    h.client.session = () => 'local#A';
    const status = { ...st(false, null), host: { platform: 'windows', hostname: 'pc', backend: 'process', role: { role: 'primary', set: true }, runtime_root: 'x' } } as unknown as R016Status;
    const sc = createScheduler({
      active: () => true,
      settings: () => ({ autoCollector: true, autoPostclose: true, postcloseTime: '15:30', syncWatchlistToPeer: false, postcloseEdgeAi: false }) as Settings,
      client: () => h.client,
      status: () => status,
      statusSid: () => statusSid,
      botRunning: () => false,
      nxtOn: () => true,
      meta: () => ({}),
      setMeta: () => undefined,
      syncToPeer: async () => ({ ok: true }),
      send: () => undefined,
    });
    await sc.tick();
    expect(h.calls.some((c) => c[0] === 'collector')).toBe(true);
    expect(h.calls.some((c) => c[0] === 'job')).toBe(false);
    expect(sc.state().lastPostcloseMsg).toContain('상태를 아직 읽지 않음');
    vi.useRealTimers();
  });
});

describe('[2026-12-13] (Codex 37th re-review) the scheduler post-close after a connection change in the tick', () => {
  it('the connection and its status both change while the collector command waits -> no post-close job this tick', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(2026, 10, 10, 15, 33));
    let sid = 'local#A';
    let statusSid = 'local#A';
    const h = fakeHost({ 'collector start': () => ((sid = 'local#B'), (statusSid = 'local#B'), { ok: true, started: true, pid: 3 }), 'job start': () => ({ ok: true }) });
    h.client.session = () => sid;
    const status = { ...st(false, null), host: { platform: 'windows', hostname: 'pc', backend: 'process', role: { role: 'primary', set: true }, runtime_root: 'x' } } as unknown as R016Status;
    const sc = createScheduler({
      active: () => true,
      settings: () => ({ autoCollector: true, autoPostclose: true, postcloseTime: '20:05', postcloseTimeRegular: '15:30', syncWatchlistToPeer: false, postcloseEdgeAi: false }) as Settings,
      client: () => h.client,
      status: () => status,
      statusSid: () => statusSid,
      botRunning: () => false,
      nxtOn: () => false,
      meta: () => ({}),
      setMeta: () => undefined,
      syncToPeer: async () => ({ ok: true }),
      send: () => undefined,
    });
    await sc.tick();
    expect(h.calls.some((c) => c[0] === 'collector')).toBe(true);
    expect(h.calls.some((c) => c[0] === 'job')).toBe(false);
    expect(sc.state().lastPostcloseMsg).toContain('상태를 아직 읽지 않음');
    vi.useRealTimers();
  });
});

describe('[2026-12-13] (Codex 39th re-review) the scheduler across a reconnect on the same place', () => {
  const primary = { platform: 'windows', hostname: 'pc', backend: 'process', role: { role: 'primary', set: true }, runtime_root: 'x' };
  it('a collector restart already done for the missing set is not repeated after a reconnect to the same paths', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(2026, 10, 10, 10, 0));
    let gen = 1;
    const h = fakeHost({ 'collector restart': () => ({ ok: true, restarted: true, pid: 9 }) });
    h.client.session = () => `${gen}|P`;
    h.client.place = () => 'P';
    const status = { ...st(false, null), collector: { running: true, missing: ['000660'] }, host: primary } as unknown as R016Status;
    const sc = createScheduler({
      active: () => true,
      settings: () => ({ autoCollector: true, autoPostclose: false, postcloseTime: '20:10', syncWatchlistToPeer: false }) as Settings,
      client: () => h.client,
      status: () => status,
      statusSid: () => h.client.sessionId(),
      meta: () => ({}),
      setMeta: () => undefined,
      syncToPeer: async () => ({ ok: true }),
      send: () => undefined,
    });
    const restarts = () => h.calls.filter((c) => c[0] === 'collector' && c[1] === 'restart').length;
    await sc.tick();
    expect(restarts()).toBe(1);
    gen = 2; // reconnect, same paths
    vi.setSystemTime(new Date(2026, 10, 10, 10, 6));
    await sc.tick();
    expect(restarts()).toBe(1);
    expect(sc.state().lastCollectorMsg).toContain('다시 시작하지 않음');
    vi.useRealTimers();
  });
  it('the connection changes while the collector command waits -> no watchlist copy this tick; the next tick copies', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(2026, 10, 10, 10, 0));
    let sid = 'local#A';
    const meta: { lastPostcloseYmd?: string; lastPostcloseSyncYmd?: string } = { lastPostcloseYmd: '20261109' };
    const h = fakeHost({
      'collector start': () => ((sid = 'local#B'), { ok: true, started: true, pid: 3 }),
      'job list': () => ({ ok: true, running: null, jobs: [{ name: 'postclose', last: { state: 'done', args: { date: '20261109' } } }] }),
    });
    h.client.session = () => sid;
    const status = { ...st(false, null), host: primary } as unknown as R016Status;
    const sync = vi.fn(async () => ({ ok: true, count: 3 }));
    const sc = createScheduler({
      active: () => true,
      settings: () => ({ autoCollector: true, autoPostclose: false, postcloseTime: '20:10', syncWatchlistToPeer: true }) as Settings,
      client: () => h.client,
      status: () => status,
      statusSid: () => h.client.sessionId(),
      meta: () => meta,
      setMeta: (p) => Object.assign(meta, p),
      syncToPeer: sync,
      send: () => undefined,
    });
    await sc.tick();
    expect(h.calls.some((c) => c[0] === 'collector')).toBe(true);
    expect(h.calls.some((c) => c[0] === 'job')).toBe(false);
    expect(sync).not.toHaveBeenCalled();
    vi.setSystemTime(new Date(2026, 10, 10, 10, 1));
    await sc.tick();
    expect(sync).toHaveBeenCalledTimes(1);
    expect(meta.lastPostcloseSyncYmd).toBe('20261109');
    vi.useRealTimers();
  });
});

describe('[2026-12-13] (Codex 39th re-review) the other-host SSH link must be the one the settings ask for', () => {
  it('an open link to another target is reconnected before the other host is read; a matching one is reused', async () => {
    let connects = 0;
    let ok = false;
    const s = setup({ peer: { status: () => st(false, 'standby') }, sshConnected: true, sshTargetOk: () => ok, onConnect: () => ((connects++), (ok = true)) });
    expect((await s.p.peerStatus()).ok).toBe(true);
    expect(connects).toBe(1);
    expect((await s.p.peerStatus()).ok).toBe(true);
    expect(connects).toBe(1);
  });
});

describe('[2026-12-14] (Codex 40th re-review) the copy setting and the restart record per place', () => {
  const primary = { platform: 'windows', hostname: 'pc', backend: 'process', role: { role: 'primary', set: true }, runtime_root: 'x' };
  it('the copy switched off while the job list is read -> nothing sent', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(2026, 10, 10, 10, 0));
    let copy = true;
    const meta: { lastPostcloseYmd?: string; lastPostcloseSyncYmd?: string } = { lastPostcloseYmd: '20261109' };
    const h = fakeHost({ 'job list': () => ((copy = false), { ok: true, running: null, jobs: [{ name: 'postclose', last: { state: 'done', args: { date: '20261109' } } }] }) });
    const sync = vi.fn(async () => ({ ok: true, count: 3 }));
    const sc = createScheduler({
      active: () => true,
      settings: () => ({ autoCollector: false, autoPostclose: false, postcloseTime: '20:10', syncWatchlistToPeer: copy }) as Settings,
      client: () => h.client,
      status: () => null,
      meta: () => meta,
      setMeta: (p) => Object.assign(meta, p),
      syncToPeer: sync,
      send: () => undefined,
    });
    await sc.tick();
    expect(h.calls.some((c) => c[0] === 'job')).toBe(true);
    expect(sync).not.toHaveBeenCalled();
    expect(meta.lastPostcloseSyncYmd).toBeUndefined();
    vi.useRealTimers();
  });
  it('syncWatchlist: the caller condition refuses the write when it leaves the queue', async () => {
    const s = setup({ peer: { 'watchlist set': () => ({ ok: true, count: 1 }) }, self: { 'watchlist get': () => ({ ok: true, header: [], codes: [{ code: '005930', name: 'A' }] }) } });
    const r = await s.p.syncWatchlist({ still: () => '꺼짐' });
    expect(r.ok).toBe(false);
    expect(r.error).toBe('꺼짐');
    expect(s.peer.calls.some((c) => c[0] === 'watchlist' && c[1] === 'set')).toBe(false);
  });
  it('a restart at another place in between does not repeat this place restart for the same missing set', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(2026, 10, 10, 10, 0));
    let place = 'A';
    const h = fakeHost({ 'collector restart': () => ({ ok: true, restarted: true, pid: 9 }) });
    h.client.session = () => place;
    h.client.place = () => place;
    const status = { ...st(false, null), collector: { running: true, missing: ['000660'] }, host: primary } as unknown as R016Status;
    const sc = createScheduler({
      active: () => true,
      settings: () => ({ autoCollector: true, autoPostclose: false, postcloseTime: '20:10', syncWatchlistToPeer: false }) as Settings,
      client: () => h.client,
      status: () => status,
      statusSid: () => h.client.sessionId(),
      meta: () => ({}),
      setMeta: () => undefined,
      syncToPeer: async () => ({ ok: true }),
      send: () => undefined,
    });
    const restarts = () => h.calls.filter((c) => c[0] === 'collector' && c[1] === 'restart').length;
    await sc.tick();
    place = 'B';
    vi.setSystemTime(new Date(2026, 10, 10, 10, 6));
    await sc.tick();
    expect(restarts()).toBe(2);
    place = 'A';
    vi.setSystemTime(new Date(2026, 10, 10, 10, 12));
    await sc.tick();
    expect(restarts()).toBe(2);
    vi.useRealTimers();
  });
});
