/*
 * Update log
 * - [2026-12-13] type=test - (Codex 16th re-review) main service(): a stop is sent even when the status read fails (the emergency
 *   stop must not end at a read error); a start / a restart still needs the status; the restart after a watch-list change
 *   (requireRunning) needs the fresh status to say running (a status without its running field is not proof)
 */
import { describe, expect, it, vi } from 'vitest';

vi.mock('electron', () => ({ dialog: {}, ipcMain: { handle: vi.fn() } }));

import { createControl, R016Client } from '../../src/bot/main/control';

type Handler = (args: string[]) => unknown;

function host(h: Record<string, Handler>) {
  const calls: string[][] = [];
  const client = R016Client.local(async (args) => {
    calls.push(args);
    const fn = h[args[0]];
    if (!fn) return { out: JSON.stringify({ ok: false, error: `invalid choice: ${args[0]}` }), err: '', code: 2 };
    const v = fn(args) as { ok?: boolean };
    return { out: JSON.stringify(v), err: '', code: v.ok === false ? 3 : 0 };
  });
  const control = createControl({
    client: () => client,
    isConnected: () => true,
    pollMs: () => 1e9,
    hostLabel: () => '이 PC',
    send: () => undefined,
    win: () => null,
    reloadConditions: async () => undefined,
  });
  return { calls, control };
}

const stopped = { generated_at: '2026-12-13T20:00:00', service: { available: true, active_state: 'inactive' }, running: false, external_r003: [] };

describe('[2026-12-13] main service() and the bot status read', () => {
  it('stop: the status read fails -> the stop is still sent', async () => {
    let n = 0;
    const h = host({ status: () => (n++ === 0 ? { ok: false, error: 'status 실패' } : stopped), stop: () => ({ ok: true }) });
    const r = await h.control.service('stop', {}, true);
    expect(h.calls.some((c) => c[0] === 'stop')).toBe(true);
    expect(r.ok).toBe(true);
  });
  it('start: the status read fails -> nothing is sent', async () => {
    const h = host({ status: () => ({ ok: false, error: 'status 실패' }), start: () => ({ ok: true }) });
    const r = await h.control.service('start', {}, true);
    expect(r.ok).toBe(false);
    expect(h.calls.some((c) => c[0] === 'start')).toBe(false);
  });
  it('restart that requires a running bot: a status without its running field is not proof -> no restart', async () => {
    const noField = { ...stopped, service: { available: true, active_state: 'active' } } as Record<string, unknown>;
    delete noField.running;
    const h = host({ status: () => noField, restart: () => ({ ok: true }) });
    const r = await h.control.service('restart', {}, true, true);
    expect(r.notRunning).toBe(true);
    expect(h.calls.some((c) => c[0] === 'restart')).toBe(false);
  });
});
