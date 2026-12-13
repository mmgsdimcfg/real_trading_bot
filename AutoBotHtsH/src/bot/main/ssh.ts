/*
 * Update log
 * - [2026-12-14] type=fix - (Codex 40th re-review) sshTarget() keeps only a digest of the proxy settings (no proxy password in a
 *   session id that reaches the renderer)
 * - [2026-12-13] type=feat - (Codex 39th re-review) sshTarget(): the target string a connect with these parameters sets (a reused
 *   connection is checked against the current settings with it)
 * - [2026-12-13] type=fix - (Codex 38th re-review) a proxy / handshake / SFTP failure of an attempt already replaced fails superseded
 * - [2026-12-13] type=fix - (Codex 37th re-review) SshSupersededError: an attempt replaced by a newer connect / close fails with it (the
 *   caller leaves the connection state alone); the proxy tunnel is checked right after it opens and each attempt cleans only its
 *   own tunnel
 * - [2026-12-13] type=fix - (Codex 36th re-review) a connect attempt number: an older attempt that gets ready / its SFTP after a newer
 *   connect() or close() no longer sets the client, SFTP or connected (it ends its client and fails)
 * - [2026-12-13] type=fix - (Codex 35th re-review) only the current client's close / error changes the shared connection state (an
 *   older client closing after a reconnect no longer clears it or reports it lost)
 * - [2026-12-13] type=fix - (Codex 34th re-review) the current client closing by itself (link lost) also ends its session number and
 *   target: a decision taken over it no longer passes as the same connection before a reconnect
 * - [2026-12-13] type=fix - (Codex 32nd re-review) target: what the current session really connected to (host / port / user /
 *   proxy), set with the client - a changed stored target does not rename a session still on the old one
 * - [2026-12-13] type=fix - (Codex 22nd / 23rd re-review) exec(..., fromCall): a read bounded by its caller's deadline counts the wait
 *   for the channel too (a channel opened after it is closed at once); any other command keeps the limit from its channel (a
 *   timeout before the channel opens would report a start / stop failed that is still sent); a synchronous throw of
 *   client.exec clears the timer
 * - [2026-11-04] type=feat - Read-only SSH access for the viewer: SFTP readdir / ranged read (byte offsets) and exec of fixed
 *   commands (date, r015_export_conditions.py). There is deliberately no write/delete/kill method in this class
 * - [2026-11-05] type=feat - SSH proxy option (same as TermH): when SshParams.proxy is set ('command' ProxyCommand / 'socks5' / 'http'),
 *   the tunnel from openProxySocket() (proxy.ts) is passed to ssh2 as cfg.sock instead of a direct TCP connection. Proxy steps and
 *   ProxyCommand stderr are emitted as 'log' events; the tunnel is destroyed on close() and on a failed connect
 * - [2026-11-05] type=feat - exec() takes an optional stdin string (written and closed right after the channel opens) for
 *   `r016_control.py watchlist set --stdin`; shellQuote/shellPath moved to shared/shell.ts (re-exported here). The class itself
 *   still has no file-write method: all server changes go through r016_control.py (main/control.ts)
 * - [2026-11-10] type=feat - implements FileHost (host.ts) next to the local host: listPrefix (the `ls <code>_*` the price reader
 *   used), readSmallFile + home() for the one-time KIS config import into the local mode. Still no write method
 * - [2026-11-25] type=fix - key login: a key path that names the public key (…​.pub) uses the private key beside it (privateKeyPath)
 */

import { Client, type ClientChannel, type SFTPWrapper, type ConnectConfig } from 'ssh2';
import { existsSync, readFileSync } from 'node:fs';
import { EventEmitter } from 'node:events';
import type { Duplex } from 'node:stream';
import { createHash } from 'node:crypto';
import { openProxySocket, type ProxyConfig } from './proxy';
import type { FileHost, RemoteEntry } from './host';
import { shellQuote } from '../shared/shell';

export type { RemoteEntry } from './host';
export { shellQuote, shellPath } from '../shared/shell';

/** [2026-11-25] the key file to log in with: a path to the PUBLIC key (id_ed25519.pub) means the private key beside it */
export function privateKeyPath(keyPath: string, exists: (p: string) => boolean = existsSync): string {
  const priv = keyPath.replace(/\.pub$/i, '');
  return priv !== keyPath && exists(priv) ? priv : keyPath;
}

export interface SshParams {
  host: string;
  port: number;
  username: string;
  authMethod: 'key' | 'password';
  keyPath: string;
  secret?: string;
  /** undefined = direct connection */
  proxy?: ProxyConfig;
}

/** [2026-12-13] (Codex 39th re-review) the target a connect with these parameters sets (SshConnection.target) */
export function sshTarget(p: Pick<SshParams, 'host' | 'port' | 'username' | 'proxy'>): string {
  // (Codex 40th re-review) the proxy only as a digest: the target is part of the session id the renderer gets (peer:status sid) and
  // a proxy config may hold its password
  const proxy = p.proxy ? createHash('sha256').update(JSON.stringify(p.proxy)).digest('hex').slice(0, 16) : null;
  return JSON.stringify([p.host, p.port || 22, p.username, proxy]);
}

/** [2026-12-13] a connect attempt replaced by a newer connect() / close() - not a connection failure of its own */
export class SshSupersededError extends Error {
  constructor() {
    super('다른 연결 시도로 바뀌어 이 연결을 닫았습니다.');
    this.name = 'SshSupersededError';
  }
}

export class SshConnection extends EventEmitter implements FileHost {
  readonly kind = 'remote' as const;
  private client: Client | null = null;
  private sftp: SFTPWrapper | null = null;
  private proxySock: Duplex | null = null;
  connected = false;

  private destroyProxySock(): void {
    const s = this.proxySock;
    this.proxySock = null;
    if (s) {
      try {
        s.destroy();
      } catch {
        /* ignore */
      }
    }
  }

  /** [2026-11-27] changes whenever the SSH client instance changes: at the start of every connect() (the old client is closed),
   *  when the new client is put in place (two overlapping connects end on different numbers) and on close(). A confirmed write
   *  is refused when the session it was read from is not the one that would run it. */
  sessionSeq = 0;
  /** [2026-12-13] the latest connect attempt (connect / close start a new one) */
  private attempt = 0;
  /** [2026-12-13] the target of the current client ('' when none) */
  target = '';

  async connect(p: SshParams): Promise<void> {
    this.sessionSeq++;
    this.close();
    const my = ++this.attempt;
    const superseded = () => my !== this.attempt;
    if (!p.host) throw new Error('호스트가 설정되지 않았습니다.');
    const cfg: ConnectConfig = {
      host: p.host,
      port: p.port || 22,
      username: p.username,
      readyTimeout: 15000,
      keepaliveInterval: 15000,
      keepaliveCountMax: 3,
    };
    if (p.authMethod === 'password') cfg.password = p.secret || '';
    else {
      if (!p.keyPath) throw new Error('개인키 파일이 설정되지 않았습니다.');
      cfg.privateKey = readFileSync(privateKeyPath(p.keyPath));
      if (p.secret) cfg.passphrase = p.secret;
    }
    let proxySock: Duplex | null = null; // this attempt's own tunnel
    if (p.proxy) {
      // Via proxy: the proxy (or the ProxyCommand program) resolves and reaches the target; ssh2 runs over the tunnel unchanged
      let sock: Duplex;
      try {
        sock = await openProxySocket(p.proxy, { host: p.host, port: cfg.port!, username: p.username }, (_code, message) =>
          this.emit('log', message ? `[proxy] ${message}` : '[proxy] 터널 연결됨'),
        );
      } catch (e) {
        // (Codex 38th re-review) a failure of an attempt already replaced is not this connection's failure
        if (superseded()) throw new SshSupersededError();
        throw e;
      }
      // (Codex 37th re-review) a newer attempt meanwhile: this tunnel is closed here, the newer one's is left alone
      if (superseded()) {
        try {
          sock.destroy();
        } catch {
          /* ignore */
        }
        throw new SshSupersededError();
      }
      this.proxySock = sock;
      proxySock = sock;
      cfg.sock = sock;
    }
    const client = new Client();
    try {
      await new Promise<void>((resolve, reject) => {
        let settled = false;
        client
          .on('ready', () => {
            settled = true;
            resolve();
          })
          .on('error', (err) => {
            if (!settled) {
              settled = true;
              reject(err);
            } else if (this.client === client) this.emit('lost', err); // (Codex 35th re-review) not for an older client
          })
          .on('close', () => {
            if (proxySock && this.proxySock === proxySock) this.destroyProxySock();
            // (Codex 35th re-review) an older client closing late (after a reconnect) leaves the current connection alone
            if (this.client !== client) return;
            const was = this.connected;
            this.connected = false;
            this.sftp = null;
            this.client = null;
            this.sessionSeq++; // (Codex 34th re-review) the session is gone even before any reconnect
            this.target = '';
            if (was) this.emit('lost', new Error('연결이 끊어졌습니다.'));
          })
          .connect(cfg);
      });
    } catch (e) {
      if (proxySock && this.proxySock === proxySock) this.destroyProxySock();
      else proxySock?.destroy();
      if (superseded()) throw new SshSupersededError(); // (Codex 38th re-review) handshake failure after a newer connect / close
      throw e;
    }
    const drop = () => {
      try {
        client.end();
      } catch {
        /* ignore */
      }
      if (proxySock && this.proxySock === proxySock) this.destroyProxySock();
      else proxySock?.destroy();
      return new SshSupersededError();
    };
    if (superseded()) throw drop(); // (Codex 36th re-review) a newer connect / close came while this one got ready
    this.client = client;
    this.target = sshTarget(p);
    this.sessionSeq++; // the client that runs commands from here on [Codex review]
    let sftp: SFTPWrapper;
    try {
      sftp = await new Promise<SFTPWrapper>((resolve, reject) => client.sftp((e, s) => (e ? reject(e) : resolve(s))));
    } catch (e) {
      if (superseded()) throw drop(); // (Codex 38th re-review) SFTP failure after a newer connect / close
      throw e;
    }
    if (superseded()) throw drop(); // ... or while its SFTP was opened: the newer one owns the state
    this.sftp = sftp;
    this.connected = true;
  }

  close(): void {
    this.attempt++; // an attempt still connecting is superseded
    const c = this.client;
    this.connected = false;
    this.sessionSeq++;
    this.target = '';
    this.client = null;
    this.sftp = null;
    if (c) {
      try {
        c.end();
      } catch {
        /* ignore */
      }
    }
    this.destroyProxySock();
  }

  private needSftp(): SFTPWrapper {
    if (!this.sftp || !this.connected) throw new Error('SSH가 연결되어 있지 않습니다.');
    return this.sftp;
  }

  readdir(dir: string): Promise<RemoteEntry[]> {
    const sftp = this.needSftp();
    return new Promise((resolve, reject) =>
      sftp.readdir(dir, (err, list) => {
        if (err) return reject(err);
        resolve(
          list.map((e) => ({
            name: e.filename,
            size: e.attrs.size,
            mtime: e.attrs.mtime * 1000,
            isDir: (e.attrs.mode & 0o170000) === 0o040000,
          })),
        );
      }),
    );
  }

  /** size / mtime of one remote file (null when it does not exist) */
  stat(path: string): Promise<{ size: number; mtime: number } | null> {
    const sftp = this.needSftp();
    return new Promise((resolve) =>
      sftp.stat(path, (err, st) => resolve(err ? null : { size: st.size, mtime: st.mtime * 1000 })),
    );
  }

  /** Read bytes [start, end) of a remote file. */
  readRange(path: string, start: number, end: number): Promise<Buffer> {
    const sftp = this.needSftp();
    if (end <= start) return Promise.resolve(Buffer.alloc(0));
    return new Promise((resolve, reject) => {
      const chunks: Buffer[] = [];
      const rs = sftp.createReadStream(path, { start, end: end - 1 });
      rs.on('data', (c: Buffer) => chunks.push(c));
      rs.on('error', reject);
      rs.on('end', () => resolve(Buffer.concat(chunks)));
    });
  }

  /** names in `dir` starting with `prefix` (one `ls` exec - cheaper than a readdir of a 3000-file data folder over SFTP) */
  async listPrefix(dir: string, prefix: string): Promise<string[]> {
    if (!/^[0-9A-Za-z_.-]*$/.test(prefix)) throw new Error(`prefix 형식 오류: ${prefix}`);
    const { out } = await this.exec(`cd ${shellQuote(dir)} 2>/dev/null && ls -1 -- ${prefix}* 2>/dev/null`, 20000);
    return out
      .split('\n')
      .map((s) => s.trim())
      .filter(Boolean);
  }

  /** whole small file (null = missing) - KIS config import */
  async readSmallFile(path: string, maxBytes = 1024 * 1024): Promise<Buffer | null> {
    const st = await this.stat(path);
    if (!st) return null;
    if (st.size > maxBytes) throw new Error(`파일이 너무 큽니다 (${st.size} bytes): ${path}`);
    return this.readRange(path, 0, st.size);
  }

  /** remote $HOME (for ~/KIS/config) */
  async home(): Promise<string> {
    const { out } = await this.exec('printf %s "$HOME"', 15000);
    const h = out.trim();
    if (!h.startsWith('/')) throw new Error(`서버 HOME 을 읽지 못했습니다: ${h}`);
    return h;
  }

  exec(cmd: string, timeoutMs = 60000, stdin?: string, fromCall = false): Promise<{ out: string; err: string; code: number | null }> {
    const client = this.client;
    if (!client || !this.connected) return Promise.reject(new Error('SSH가 연결되어 있지 않습니다.'));
    return new Promise((resolve, reject) => {
      // [2026-12-13] (Codex 22nd / 23rd re-review) fromCall: the limit starts at the call (a read past its caller's deadline must
      // not hold the control lane; one whose channel opens after it is closed at once). Otherwise from the channel: ssh2 sends
      // the command as soon as the channel opens, so a timeout before that would call a start / stop failed that still runs
      let done = false;
      let open: { close: () => void } | null = null;
      let timer: ReturnType<typeof setTimeout> | undefined;
      const expire = () => {
        done = true;
        try {
          open?.close();
        } catch {
          /* ignore */
        }
        reject(new Error(`원격 명령 시간 초과 (${timeoutMs / 1000}s)`));
      };
      if (fromCall) timer = setTimeout(expire, timeoutMs);
      const onChannel = (err: Error | undefined, stream: ClientChannel) => {
        if (err) {
          clearTimeout(timer);
          if (!done) reject(err);
          return;
        }
        if (done) {
          try {
            stream.close();
          } catch {
            /* ignore */
          }
          return;
        }
        open = stream;
        if (!fromCall) timer = setTimeout(expire, timeoutMs);
        let out = '';
        let errOut = '';
        stream.on('data', (d: Buffer) => (out += d.toString('utf8')));
        stream.stderr.on('data', (d: Buffer) => (errOut += d.toString('utf8')));
        stream.on('close', (code: number | null) => {
          clearTimeout(timer);
          resolve({ out, err: errOut, code });
        });
        if (stdin !== undefined) stream.end(stdin, 'utf8');
      };
      try {
        client.exec(cmd, onChannel);
      } catch (e) {
        clearTimeout(timer); // the socket not writable: ssh2 throws instead of calling back
        done = true;
        reject(e);
      }
    });
  }
}
