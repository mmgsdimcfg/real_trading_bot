/*
 * Update log
 * - [2026-12-13] type=test - (Codex 23rd re-review) the channel and the command reply as two steps (ssh2 sends the command when the
 *   channel opens): a command without fromCall is timed from its channel (no timeout before it is sent); a synchronous throw of
 *   client.exec clears the timer
 * - [2026-12-13] type=test - (Codex 22nd re-review) SshConnection.exec: the time limit counts from the call (a channel that opens
 *   late is part of it), and a channel opened after the limit is closed at once
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { SshConnection } from '../../src/bot/main/ssh';

/** a fake ssh2 client: exec opens its channel after openMs (the command is sent then - `sent`), calls back, and the command
 *  answers after answerMs */
function fake(openMs: number, answerMs: number, throws = false) {
  const closed: string[] = [];
  const sent: string[] = [];
  const client = {
    exec(cmd: string, cb: (err: Error | undefined, stream: unknown) => void) {
      if (throws) throw new Error('Not connected');
      setTimeout(() => {
        sent.push(cmd);
        const on: Record<string, (x?: unknown) => void> = {};
        const stream = {
          on: (ev: string, f: (x?: unknown) => void) => ((on[ev] = f), stream),
          stderr: { on: () => undefined },
          end: () => undefined,
          close: () => {
            closed.push(cmd);
            on.close?.(null);
          },
        };
        cb(undefined, stream);
        setTimeout(() => {
          on.data?.(Buffer.from('{"ok":true}'));
          on.close?.(0);
        }, answerMs);
      }, openMs);
    },
  };
  const c = new SshConnection();
  (c as unknown as { client: unknown }).client = client;
  c.connected = true;
  return { c, closed, sent };
}

afterEach(() => vi.useRealTimers());

describe('[2026-12-13] SshConnection.exec time limit', () => {
  it('the channel opening late counts: a 1 s limit with a 5 s channel wait ends at 1 s, and the late channel is closed', async () => {
    vi.useFakeTimers();
    const { c, closed } = fake(5_000, 10);
    let res: unknown = 'pending';
    c.exec('status', 1_000, undefined, true).then(
      (r) => (res = r),
      (e: Error) => (res = e.message),
    );
    await vi.advanceTimersByTimeAsync(1_100);
    expect(res).toContain('시간 초과');
    await vi.advanceTimersByTimeAsync(5_000);
    expect(closed).toEqual(['status']);
  });
  it('a command without fromCall (start / stop): timed from its channel - a slow channel is no timeout, the reply comes', async () => {
    vi.useFakeTimers();
    const { c, sent } = fake(5_000, 10);
    let res: unknown = 'pending';
    void c.exec('start', 1_000).then((r) => (res = r), (e: Error) => (res = e.message));
    await vi.advanceTimersByTimeAsync(1_100);
    expect(res).toBe('pending');                                    // not reported failed while it is still to be sent
    await vi.advanceTimersByTimeAsync(5_000);
    expect(sent).toEqual(['start']);
    expect(res).toMatchObject({ code: 0 });
  });
  it('client.exec throws (socket not writable): rejected at once, no timer left', async () => {
    vi.useFakeTimers();
    const { c } = fake(10, 10, true);
    await expect(c.exec('status', 60_000, undefined, true)).rejects.toThrow('Not connected');
    expect(vi.getTimerCount()).toBe(0);
  });
  it('a quick channel answers normally', async () => {
    vi.useFakeTimers();
    const { c, closed } = fake(10, 10);
    const p = c.exec('status', 1_000);
    await vi.advanceTimersByTimeAsync(50);
    expect(await p).toMatchObject({ out: '{"ok":true}', code: 0 });
    expect(closed).toEqual([]);
  });
});
