/*
 * Update log
 * - [2026-12-13] type=test - (Codex 34th re-review) the SSH client closing by itself (link lost, no reconnect yet) ends its session
 *   number and target - a check made over it no longer counts as the same connection
 */
import { describe, expect, it, vi } from 'vitest';
import { EventEmitter } from 'node:events';

const made: EventEmitter[] = [];
vi.mock('ssh2', () => ({
  Client: class extends EventEmitter {
    constructor() {
      super();
      made.push(this);
    }
    connect() {
      setTimeout(() => this.emit('ready'), 0);
      return this;
    }
    sftp(cb: (e: Error | undefined, s: unknown) => void) {
      cb(undefined, {});
    }
    end() {
      this.emit('close');
    }
  },
}));

import { SshConnection } from '../../src/bot/main/ssh';

describe('SshConnection session identity (Codex 34th re-review)', () => {
  it('a lost link changes sessionSeq and clears target before any reconnect', async () => {
    const c = new SshConnection();
    c.on('lost', () => undefined);
    await c.connect({ host: 'pi', port: 22, username: 'u', authMethod: 'password', secret: 'x' } as never);
    const seq = c.sessionSeq;
    expect(c.target).toBe(JSON.stringify(['pi', 22, 'u', null]));
    made[made.length - 1].emit('close'); // the link drops by itself
    expect(c.connected).toBe(false);
    expect(c.sessionSeq).not.toBe(seq);
    expect(c.target).toBe('');
  });
});
