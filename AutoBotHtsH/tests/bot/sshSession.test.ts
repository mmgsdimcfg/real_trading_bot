/*
 * Update log
 * - [2026-12-13] type=test - (Codex 39th re-review) an SFTP failure of a replaced attempt fails superseded; sshTarget = target
 * - [2026-12-13] type=test - (Codex 38th re-review) a handshake / proxy failure of an attempt already replaced fails superseded
 * - [2026-12-13] type=test - (Codex 37th re-review) tunnels opening in reverse order: the older attempt fails superseded and closes
 *   only its own tunnel, the newer keeps its own; the superseded error class
 * - [2026-12-13] type=test - (Codex 36th re-review) an older attempt's late SFTP does not take over a newer connection
 * - [2026-12-13] type=test - (Codex 35th re-review) an older client's late close / error after a reconnect changes nothing
 * - [2026-12-13] type=test - (Codex 34th re-review) the SSH client closing by itself (link lost, no reconnect yet) ends its session
 *   number and target - a check made over it no longer counts as the same connection
 */
import { describe, expect, it, vi } from 'vitest';
import { EventEmitter } from 'node:events';

const made: EventEmitter[] = [];
let lateClose = false; // end() does not close at once (the close event comes later)
let holdSftp = false; // the SFTP callback waits until released
let failHandshake = false; // the next client's handshake fails
const heldSftp: ((err?: Error) => void)[] = [];
vi.mock('ssh2', () => ({
  Client: class extends EventEmitter {
    constructor() {
      super();
      made.push(this);
    }
    connect() {
      const fail = failHandshake;
      setTimeout(() => (fail ? this.emit('error', new Error('auth failed')) : this.emit('ready')), 0);
      return this;
    }
    sftp(cb: (e: Error | undefined, s: unknown) => void) {
      const me = { from: made.indexOf(this) };
      if (holdSftp) heldSftp.push((err?: Error) => cb(err, err ? undefined : me));
      else cb(undefined, me);
    }
    end() {
      if (!lateClose) this.emit('close');
    }
  },
}));

const proxyWait: ((s: unknown) => void)[] = [];
const proxyFail: ((e: Error) => void)[] = [];
vi.mock('../../src/bot/main/proxy', () => ({
  // each tunnel opens (or fails) when the test says
  openProxySocket: () =>
    new Promise((res, rej) => {
      proxyWait.push(res);
      proxyFail.push(rej);
    }),
}));

import { SshConnection, SshSupersededError, sshTarget } from '../../src/bot/main/ssh';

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
  it('an older client closing late after a reconnect leaves the new connection alone (Codex 35th re-review)', async () => {
    const c = new SshConnection();
    let lost = 0;
    c.on('lost', () => lost++);
    lateClose = true;
    await c.connect({ host: 'pi', port: 22, username: 'u', authMethod: 'password', secret: 'x' } as never);
    const old = made[made.length - 1];
    await c.connect({ host: 'pi', port: 22, username: 'u', authMethod: 'password', secret: 'x' } as never); // reconnect
    const seq = c.sessionSeq;
    old.emit('close'); // the first client's close arrives now
    old.emit('error', new Error('late'));
    expect(c.connected).toBe(true);
    expect(c.sessionSeq).toBe(seq);
    expect(c.target).not.toBe('');
    expect(lost).toBe(0);
    lateClose = false;
  });
  it('an older attempt whose SFTP opens after a newer connect does not take the connection over (Codex 36th re-review)', async () => {
    const c = new SshConnection();
    c.on('lost', () => undefined);
    holdSftp = true;
    const first = c.connect({ host: 'pi', port: 22, username: 'u', authMethod: 'password', secret: 'x' } as never);
    const firstDone = first.then(() => 'ok', (e: Error) => e.message);
    await new Promise((r) => setTimeout(r, 5)); // ready; its SFTP is held
    holdSftp = false;
    await c.connect({ host: 'pi2', port: 22, username: 'u', authMethod: 'password', secret: 'x' } as never);
    const seq = c.sessionSeq;
    heldSftp.shift()!(); // the first attempt's SFTP opens now
    expect(await firstDone).toContain('다른 연결 시도');
    await expect(first).rejects.toBeInstanceOf(SshSupersededError); // the caller leaves the state alone on this
    expect(c.connected).toBe(true);
    expect(c.sessionSeq).toBe(seq);
    expect(c.target).toBe(JSON.stringify(['pi2', 22, 'u', null]));
    expect((c as unknown as { sftp: { from: number } }).sftp.from).toBe(made.length - 1); // the newer client's SFTP
  });
});

describe('proxy tunnels opening in reverse order (Codex 37th re-review)', () => {
  it('the older attempt closes only its own tunnel and fails superseded; the newer keeps its tunnel', async () => {
    const c = new SshConnection();
    c.on('lost', () => undefined);
    c.on('log', () => undefined);
    const mk = (n: string) => ({ n, destroyed: false, destroy() { this.destroyed = true; } });
    const proxy = { kind: 'socks5', host: 'p', port: 1080 } as never;
    const a = c.connect({ host: 'pi', port: 22, username: 'u', authMethod: 'password', secret: 'x', proxy } as never);
    const aDone = a.then(() => 'ok', (e: unknown) => e);
    await new Promise((r) => setTimeout(r, 1));
    const b = c.connect({ host: 'pi', port: 22, username: 'u', authMethod: 'password', secret: 'x', proxy } as never);
    await new Promise((r) => setTimeout(r, 1));
    const sockA = mk('A');
    const sockB = mk('B');
    proxyWait[1](sockB); // the newer tunnel opens first
    await b;
    proxyWait[0](sockA); // then the older one
    expect(await aDone).toBeInstanceOf(SshSupersededError);
    expect(sockA.destroyed).toBe(true);
    expect(sockB.destroyed).toBe(false);
    expect((c as unknown as { proxySock: unknown }).proxySock).toBe(sockB);
    expect(c.connected).toBe(true);
  });
});

describe('failures of a replaced attempt (Codex 38th re-review)', () => {
  const params = (host: string, proxy?: unknown) => ({ host, port: 22, username: 'u', authMethod: 'password', secret: 'x', proxy }) as never;
  it('a handshake failing after a newer connect fails superseded, the newer connects', async () => {
    const c = new SshConnection();
    c.on('lost', () => undefined);
    failHandshake = true;
    const a = c.connect(params('pi'));
    const aDone = a.then(() => 'ok', (e: unknown) => e);
    failHandshake = false;
    await c.connect(params('pi2'));
    const e = await aDone;
    expect(e).toBeInstanceOf(SshSupersededError);
    expect(c.connected).toBe(true);
    expect(c.target).toBe(JSON.stringify(['pi2', 22, 'u', null]));
  });
  it('a handshake failing with no newer attempt is its own error', async () => {
    const c = new SshConnection();
    failHandshake = true;
    const e = await c.connect(params('pi')).then(() => 'ok', (x: unknown) => x);
    failHandshake = false;
    expect(e).not.toBeInstanceOf(SshSupersededError);
    expect((e as Error).message).toBe('auth failed');
  });
  it('a proxy failing after a newer connect fails superseded', async () => {
    const c = new SshConnection();
    c.on('lost', () => undefined);
    c.on('log', () => undefined);
    const proxy = { kind: 'socks5', host: 'p', port: 1080 };
    const base = proxyWait.length;
    const a = c.connect(params('pi', proxy));
    const aDone = a.then(() => 'ok', (e: unknown) => e);
    await new Promise((r) => setTimeout(r, 1));
    const b = c.connect(params('pi', proxy));
    await new Promise((r) => setTimeout(r, 1));
    proxyFail[base](new Error('proxy refused')); // the older tunnel fails now
    expect(await aDone).toBeInstanceOf(SshSupersededError);
    proxyWait[base + 1]({ destroy() {} });
    await b;
    expect(c.connected).toBe(true);
  });
});

describe('SFTP failure of a replaced attempt (Codex 39th re-review)', () => {
  it('fails superseded; the newer connection keeps its state and SFTP', async () => {
    const c = new SshConnection();
    c.on('lost', () => undefined);
    holdSftp = true;
    const first = c.connect({ host: 'pi', port: 22, username: 'u', authMethod: 'password', secret: 'x' } as never);
    const firstDone = first.then(() => 'ok', (e: unknown) => e);
    await new Promise((r) => setTimeout(r, 5));
    holdSftp = false;
    await c.connect({ host: 'pi2', port: 0, username: 'u', authMethod: 'password', secret: 'x' } as never);
    heldSftp.shift()!(new Error('sftp boom'));
    expect(await firstDone).toBeInstanceOf(SshSupersededError);
    expect(c.connected).toBe(true);
    expect(c.target).toBe(sshTarget({ host: 'pi2', port: 0, username: 'u' }));
    expect(c.target).toBe(JSON.stringify(['pi2', 22, 'u', null]));
    expect((c as unknown as { sftp: { from: number } }).sftp.from).toBe(made.length - 1);
  });
});

describe('sshTarget keeps no proxy secret (Codex 40th re-review)', () => {
  it('the proxy is a digest: no password in the text, the same settings in two objects give the same target', () => {
    const a = { host: 'pi', port: 22, username: 'u', proxy: { type: 'socks5', host: 'p', port: 1080, username: 'pu', password: 'S3cret!' } } as never;
    const b = { host: 'pi', port: 22, username: 'u', proxy: { type: 'socks5', host: 'p', port: 1080, username: 'pu', password: 'S3cret!' } } as never;
    expect(sshTarget(a)).not.toContain('S3cret');
    expect(sshTarget(a)).toBe(sshTarget(b));
    expect(sshTarget({ ...(a as object), proxy: { type: 'socks5', host: 'p', port: 1080, username: 'pu', password: 'other' } } as never)).not.toBe(sshTarget(a));
    expect(sshTarget({ host: 'pi', port: 0, username: 'u' })).toBe(JSON.stringify(['pi', 22, 'u', null]));
  });
});
