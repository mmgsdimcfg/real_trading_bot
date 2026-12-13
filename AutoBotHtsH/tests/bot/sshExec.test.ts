/*
 * Update log
 * - [2026-12-13] type=test - (Codex 22nd re-review) SshConnection.exec: the time limit counts from the call (a channel that opens
 *   late is part of it), and a channel opened after the limit is closed at once
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { SshConnection } from '../../src/bot/main/ssh';

/** a fake ssh2 client: exec opens its channel after openMs; the channel answers after answerMs */
function fake(openMs: number, answerMs: number) {
  const closed: string[] = [];
  const client = {
    exec(cmd: string, cb: (err: Error | undefined, stream: unknown) => void) {
      setTimeout(() => {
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
  return { c, closed };
}

afterEach(() => vi.useRealTimers());

describe('[2026-12-13] SshConnection.exec time limit', () => {
  it('the channel opening late counts: a 1 s limit with a 5 s channel wait ends at 1 s, and the late channel is closed', async () => {
    vi.useFakeTimers();
    const { c, closed } = fake(5_000, 10);
    let res: unknown = 'pending';
    c.exec('status', 1_000).then(
      (r) => (res = r),
      (e: Error) => (res = e.message),
    );
    await vi.advanceTimersByTimeAsync(1_100);
    expect(res).toContain('시간 초과');
    await vi.advanceTimersByTimeAsync(5_000);
    expect(closed).toEqual(['status']);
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
