/*
 * Update log
 * - [2026-12-14] type=fix - (Codex 40th re-review) importKisConfig reconnects a link of older SSH settings; the guardStart reuse and
 *   the start's guard follow the other host's session id, which now changes when the SSH settings no longer match the open link
 * - [2026-12-13] type=fix - (Codex 39th re-review) an open SSH link to another target than the current settings is reconnected
 *   before the other host is used (deps.sshTargetOk)
 * - [2026-12-13] type=fix - (Codex 36th re-review) peer:role writes need the shown status's sid (none / empty -> refused; the role
 *   read needs none)
 * - [2026-12-13] type=fix - (Codex 35th re-review) peer:role(role, sid): the other host's connection its shown status was read on -
 *   the standby write is pinned to it, the primary switch refused when the other host is no longer on it
 * - [2026-12-13] type=fix - (Codex 34th re-review) peer:role: the other host's primary write and this host's undo also check both
 *   connections when they leave their queues (a refused one is reported as a partial switch)
 * - [2026-12-13] type=fix - (Codex 33rd re-review) guardStart: this host's primary write is refused once the other host's connection
 *   changed too; an asked start whose other host reconnected meanwhile checks it again once (was refused); peer:role checks both
 *   connections right after the dialog and before each write (none written when the other host changed in the dialog); the
 *   watchlist copy checks its source again after the other host is reached and when the write leaves the queue
 * - [2026-12-13] type=fix - (Codex 29th re-review, user 2026-12-13 A: connection pinning) guardStart reuses a passed check only for
 *   the same connections of both hosts (R016Client.sessionId in the key; not kept when one changed during the check); the other
 *   host's standby write carries the start's send guard and is pinned to the connection its status was read on; the watch-list
 *   copy to the other host is pinned to the connection before its confirmation
 * - [2026-12-13] type=fix - (Codex 28th re-review) guardStart(self, guard): this host's role write (-> primary) carries the start's
 *   send guard (not sent on another connection than the start was decided on)
 * - [2026-12-13] type=fix - (Codex 23rd re-review) peer:stop: an answer processed past the deadline is not used
 * - [2026-12-13] type=fix - (Codex 22nd re-review) peer:stop: the reads after the stop carry the absolute deadline (not run past it)
 * - [2026-12-13] type=fix - (Codex 20th re-review) peer:stop: each status read after the stop is bounded by the settle time left
 * - [2026-12-13] type=fix - (Codex 19th re-review) peer:stop judges the stop by the other host's status after it (stopOutcome): an r003
 *   outside its service / the unit still up -> not ok "아직 실행 중"; the status not read or without proof -> ok + stopUnconfirmed
 * - [2026-11-10] type=feat - The other host (one KIS account, two places that can run r003): in local mode the Raspberry Pi over SSH
 *   (connected on demand), in remote mode this PC (when the local mode is set up). peer:* IPC - status, role get/set, stop its
 *   r003, doctor, copy this host's watchlist there, one-time KIS config import (Pi ~/KIS/config/kis_devlp.yaml -> this PC's
 *   %USERPROFILE%\KIS\config, never overwritten without asking). guardStart() runs before every r003 start/restart: the other
 *   host must not be trading (refuse), is switched to standby (its r003 then refuses to start, its g022 cron opens no websocket),
 *   and this host is switched to primary. An unreachable other host needs the user's explicit confirmation
 * - [2026-11-10] type=fix - Codex review: guardStart works on the client pinned by the caller's operation; any failure while asking
 *   the other host (timeout, dropped link, local Python error) is "unknown" -> confirmation; broken local settings count as unknown
 *   once the local mode was ever used (a detached local r003 may still trade); this host is always written primary explicitly;
 *   switching the other host to primary first makes this host standby (roles stay exclusive, undone on failure)
 * - [2026-12-01] type=perf - (user 2026-12-01: the collector / r003 buttons waited for the other host, 2 ~ 4 s over SSH) a cleanly
 *   passed guardStart is reused for GUARD_REUSE_MS (60 s) on the same host pair - any role change made by the app drops it, and
 *   r016 refuses starts on a standby host itself; this host's `role get` is read while the other host is asked
 */

import { ipcMain, type BrowserWindow } from 'electron';
import { existsSync, mkdirSync, writeFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { join } from 'node:path';
import type { RunMode } from '../shared/types';
import {
  peerDecision,
  watchlistStdin,
  type DoctorReport,
  type R016Status,
  stopOutcome,
  type RoleInfo,
  type WatchlistDoc,
  type WatchlistSetResult,
} from '../shared/control';
import { confirmBox, R016_SERVICE_TIMEOUT, SESSION_CHANGED, type R016Client } from './control';
import type { SshConnection } from './ssh';

export interface PeerDeps {
  mode: () => RunMode;
  ssh: SshConnection;
  connectSsh: () => Promise<void>;
  /** remote host configured (SSH host set) */
  remoteConfigured: () => boolean;
  /** [2026-12-13] (Codex 39th re-review) the open SSH connection goes to the target of the current settings (false -> reconnect) */
  sshTargetOk?: () => boolean;
  /** '' when the local mode can run here */
  localProblem: () => string;
  remoteClient: R016Client;
  localClient: R016Client;
  /** the local mode connected successfully at least once on this PC (a local r003 may exist even if the settings broke since) */
  localEverUsed: () => boolean;
  win: () => BrowserWindow | null;
  log: (msg: string) => void;
}

const errMsg = (e: unknown) => String((e as Error)?.message || e).split('\n')[0];
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
/** [2026-12-13] how long peer:stop waits for the other host's unit to leave a transitional state */
export const PEER_STOP_SETTLE_MS = 30000;
/** [2026-12-01] how long a passed other-host check is used again (collector / r003 buttons pressed one after another) */
export const GUARD_REUSE_MS = 60000;
const isOldServer = (s: string | undefined) => /invalid choice/.test(s || '');

export function createPeer(deps: PeerDeps) {
  /** role switches in progress (the run mode must not change under them) */
  let busyCount = 0;
  /** [2026-12-01] the last guardStart that passed cleanly (see guardStart) - dropped by any role change made here */
  let passed: { self: R016Client; key: string; at: number; peerAt: string } | null = null;
  const peerKind = (): RunMode => (deps.mode() === 'local' ? 'remote' : 'local');
  const peerLabel = () => (peerKind() === 'remote' ? '라즈베리파이' : '이 PC (로컬)');
  const selfClient = () => (deps.mode() === 'local' ? deps.localClient : deps.remoteClient);

  /** client of the other host, connecting SSH when needed. null + reason when it is not set up / not reachable. */
  async function peerClient(): Promise<{ client: R016Client | null; reason?: string; notConfigured?: boolean }> {
    if (peerKind() === 'remote') {
      if (!deps.remoteConfigured()) return { client: null, reason: 'SSH 설정이 없습니다', notConfigured: true };
      // (Codex 39th re-review) an SSH link opened for older settings (an attempt that finished after a switch / settings change)
      // is not reused for the other host
      if (!deps.ssh.connected || (deps.sshTargetOk && !deps.sshTargetOk())) {
        try {
          await deps.connectSsh();
        } catch (e) {
          return { client: null, reason: `SSH 연결 실패: ${errMsg(e)}` };
        }
      }
      return { client: deps.remoteClient };
    }
    const p = deps.localProblem();
    if (p) return { client: null, reason: p, notConfigured: true };
    return { client: deps.localClient };
  }

  /** never throws: a dropped SSH link / timeout / local Python failure is "unknown" (the guard then asks the user).
   *  sid [2026-12-13]: the connection the status was read over (a write decided on it is pinned to it) */
  async function peerStatus(): Promise<{ ok: boolean; data?: R016Status; error?: string; notConfigured?: boolean; sid?: string }> {
    try {
      const pc = await peerClient();
      if (!pc.client) return { ok: false, error: pc.reason, notConfigured: pc.notConfigured };
      const sid = pc.client.sessionId();
      const r = await pc.client.run<R016Status>(['status']);
      return r.ok && r.data ? { ok: true, data: r.data, sid } : { ok: false, error: r.error, sid };
    } catch (e) {
      return { ok: false, error: errMsg(e) };
    }
  }

  /** send [2026-12-13]: guard / pin of the write (connection pinning) */
  async function setRoleOn(client: R016Client, role: 'primary' | 'standby', label: string, send: { guard?: () => string | null; pin?: string } = {}): Promise<{ ok: boolean; error?: string; oldServer?: boolean; data?: RoleInfo | null }> {
    try {
      const r = await client.run<RoleInfo>(['role', 'set', role, '--note', `AutoBotH (${deps.mode() === 'local' ? '노트북 메인' : '라즈베리파이 메인'})`], send);
      if (!r.ok && isOldServer(`${r.error} ${r.stderr}`)) {
        return { ok: false, oldServer: true, error: `${label}의 코드가 이전 버전이라 role 명령이 없습니다 (git pull 필요).` };
      }
      return { ok: r.ok, error: r.error, data: r.data };
    } catch (e) {
      return { ok: false, error: errMsg(e) };
    }
  }

  async function setPeerRole(role: 'primary' | 'standby', send: { guard?: () => string | null; pin?: string } = {}): Promise<{ ok: boolean; error?: string; oldServer?: boolean; data?: RoleInfo | null }> {
    const pc = await peerClient();
    if (!pc.client) return { ok: false, error: pc.reason };
    return setRoleOn(pc.client, role, peerLabel(), send);
  }
  /** [2026-12-13] (connection pinning) both hosts' connections now (the other host's client is not connected here) */
  const peerSid = () => (peerKind() === 'remote' ? deps.remoteClient : deps.localClient).sessionId();
  const sessionsKey = (self: R016Client) => `${peerKind()}|${deps.mode()}|${self.sessionId()}|${peerSid()}`;
  /** [2026-12-13] (Codex 32nd re-review) a refusal once the other host's connection is no longer the one its check was about */
  const peerMoved = (at: string) => () => (peerSid() === at ? null : `${peerLabel()} 연결이 바뀌어 취소했습니다 (명령 안 보냄).`);

  const confirm = (title: string, message: string, detail: string, ok: string) => confirmBox(deps.win(), title, message, detail, ok);

  /**
   * Before start/restart of r003 on the connected host (see header). `self` is the client of the host being started - pinned by
   * the caller for the whole operation, so a run-mode switch in between cannot redirect it.
   */
  async function guardStart(self: R016Client, guard?: () => string | null, rechecked = false): Promise<{ ok: boolean; error?: string; cancelled?: boolean; peerGuard?: () => string | null }> {
    // [2026-12-01] (user 2026-12-01: the collector buttons waited) a check passed for this very host / other host within
    // GUARD_REUSE_MS is used again: what it proved (other host standby + not trading, this host primary) can only change through a
    // role switch, and r016 refuses r003 / collector starts on a standby host by itself - so nothing unchecked can start here
    // [2026-12-13] (connection pinning) the connections of both hosts are part of the key: a check of other connections is not reused
    if (passed && passed.self === self && passed.key === sessionsKey(self) && Date.now() - passed.at < GUARD_REUSE_MS) return { ok: true, peerGuard: peerMoved(passed.peerAt) };
    passed = null;
    const label = peerLabel();
    // [2026-12-01] this host's role is read while the other host is asked (read-only; the write below still waits for the decision)
    const selfRole = self.run<RoleInfo>(['role', 'get']).catch((e: unknown) => ({ ok: false, error: errMsg(e), data: null, stderr: '' }) as { ok: boolean; error?: string; data: RoleInfo | null; stderr: string });
    const ps = await peerStatus();
    const key = sessionsKey(self); // what the check is about (the other host may have been connected just now)
    // (Codex 32nd re-review) an answer read over another connection of the other host than the one now is no proof of it
    if (ps.sid !== undefined && ps.sid !== peerSid()) return { ok: false, error: `${label} 연결이 바뀌어 확인하지 못했습니다. 다시 시도하세요.` };
    const peerAt = ps.sid ?? peerSid();
    // (Codex 33rd re-review) this host's primary write too: not once the other host's connection is not the one checked
    const both = () => guard?.() ?? peerMoved(peerAt)();
    const done = async (clean: boolean) => {
      const r = await selfPrimary(self, selfRole, both);
      // kept only when neither connection changed during the check
      if (r.ok && clean && sessionsKey(self) === key && peerAt === peerSid()) passed = { self, key, at: Date.now(), peerAt };
      // the start itself is refused at its queue once the other host's connection changed (peerGuard)
      return r.ok ? { ...r, peerGuard: peerMoved(peerAt) } : r;
    };
    // remote-only users (the local mode never used on this PC) keep the old behaviour - this PC cannot have an r003 started by
    // the app. Once it was used, broken local settings are NOT proof that no local r003 runs (it is detached) -> ask.
    if (!ps.ok && ps.notConfigured && peerKind() === 'local' && !deps.localEverUsed()) return done(true);
    const d = peerDecision(ps.ok ? ps.data! : null, ps.error, label);
    if (d.action === 'refuse') return { ok: false, error: d.reason };
    if (d.action === 'ask') {
      const go = await confirm(
        'r003 실행 - 다른 호스트 확인',
        d.reason,
        `같은 계좌를 ${label}와 동시에 매매하면 주문이 두 번 나갈 수 있습니다. ${label}에서 r003이 돌고 있지 않음을 직접 확인했다면 계속하세요.`,
        '확인했고 계속',
      );
      if (!go) return { ok: false, cancelled: true };
      // (Codex 33rd re-review) the other host reconnected while the dialog was open (a read that failed before may answer now):
      // check it once more instead of refusing the start the user confirmed
      if (peerSid() !== peerAt && !rechecked) return guardStart(self, guard, true);
      return done(false); // an unconfirmed other host is asked again every time
    } else if (d.action === 'standby') {
      // (connection pinning) not sent when this host's connection changed (the start's guard) or the other host's since its status
      const r = await setPeerRole('standby', { guard: both, ...(ps.sid !== undefined ? { pin: ps.sid } : {}) });
      if (!r.ok) {
        if (r.oldServer) {
          const go = await confirm('r003 실행 - standby 설정 불가', r.error || '', `${label}에서 r003과 틱 수집기(g022 cron)가 돌지 않게 직접 막아야 합니다. 계속할까요?`, '계속');
          if (!go) return { ok: false, cancelled: true };
          return done(false);
        } else return { ok: false, error: `${label}를 standby 로 바꾸지 못했습니다: ${r.error}` };
      } else deps.log(`${label}를 standby 로 바꿨습니다.`);
    }
    return done(true);
  }

  /** this host: -> primary, written explicitly (also when there was no role file - the scheduler's collector needs it).
   *  pre [2026-12-01]: its `role get`, already asked (in parallel with the other host) */
  async function selfPrimary(self: R016Client, pre?: Promise<{ ok: boolean; error?: string; data: RoleInfo | null; stderr: string }>, guard?: () => string | null): Promise<{ ok: boolean; error?: string }> {
    try {
      const r = pre ? await pre : await self.run<RoleInfo>(['role', 'get']);
      if (!r.ok) return isOldServer(`${r.error} ${r.stderr}`) ? { ok: true } : { ok: false, error: `역할 확인 실패: ${r.error}` };
      if (r.data?.role === 'primary' && r.data.set) return { ok: true };
      const s = await self.run<RoleInfo>(['role', 'set', 'primary', '--note', 'AutoBotH start'], guard ? { guard } : {});
      return s.ok ? { ok: true } : { ok: false, error: `이 호스트를 primary 로 바꾸지 못했습니다: ${s.error}` };
    } catch (e) {
      return { ok: false, error: `역할 확인 실패: ${errMsg(e)}` };
    }
  }

  /** this host's watchlist -> the other host (r016 watchlist set there, with its backup) */
  /** pins [2026-12-13]: the connections the copy was decided on (connection pinning) - dst the other host's, src this host's
   *  (Codex 32nd re-review: a run-mode switch in between would turn the copy around) */
  /** pins.still [2026-12-14] (Codex 40th re-review): a condition of the caller checked when the write leaves the queue (the
   *  scheduler's automatic copy still switched on) - its text refuses the write */
  async function syncWatchlist(pins: { src?: string; dst?: string; still?: () => string | null } = {}): Promise<{ ok: boolean; error?: string; count?: number; data?: WatchlistSetResult | null }> {
    const self = selfClient();
    const srcMoved = () => pins.src !== undefined && (selfClient() !== self || self.sessionId() !== pins.src);
    if (srcMoved()) return { ok: false, error: `이 호스트 ${SESSION_CHANGED}` };
    const src = await self.run<WatchlistDoc>(['watchlist', 'get']);
    if (srcMoved()) return { ok: false, error: `이 호스트 ${SESSION_CHANGED}` };
    if (!src.ok || !src.data) return { ok: false, error: `감시목록 읽기 실패: ${src.error}` };
    const rows = src.data.codes || [];
    if (!rows.length) return { ok: false, error: '감시목록이 비어 있습니다.' };
    const pc = await peerClient();
    if (!pc.client) return { ok: false, error: pc.reason };
    // (Codex 33rd re-review) the source again after the other host was reached, and when the write leaves the queue
    if (srcMoved()) return { ok: false, error: `이 호스트 ${SESSION_CHANGED}` };
    const r = await pc.client.run<WatchlistSetResult>(['watchlist', 'set', '--stdin'], {
      stdin: watchlistStdin(rows),
      guard: () => (srcMoved() ? `이 호스트 ${SESSION_CHANGED}` : (pins.still?.() ?? null)),
      ...(pins.dst !== undefined ? { pin: pins.dst } : {}),
    });
    return { ok: r.ok, error: r.error, count: rows.length, data: r.data };
  }

  /** Raspberry Pi ~/KIS/config/kis_devlp.yaml -> %USERPROFILE%\KIS\config\kis_devlp.yaml (local mode setup) */
  async function importKisConfig(): Promise<{ ok: boolean; error?: string; cancelled?: boolean; path?: string }> {
    if (!deps.remoteConfigured()) return { ok: false, error: 'SSH 설정이 없습니다.' };
    // (Codex 40th re-review) a link opened for older SSH settings is not the Raspberry Pi the settings name now
    if (!deps.ssh.connected || (deps.sshTargetOk && !deps.sshTargetOk())) await deps.connectSsh();
    const home = await deps.ssh.home();
    const buf = await deps.ssh.readSmallFile(`${home}/KIS/config/kis_devlp.yaml`, 256 * 1024);
    if (!buf) return { ok: false, error: `라즈베리파이에 ${home}/KIS/config/kis_devlp.yaml 이 없습니다.` };
    const dir = join(homedir(), 'KIS', 'config');
    const dest = join(dir, 'kis_devlp.yaml');
    const detail = `앱키·시크릿·계좌번호가 들어 있는 파일입니다. ${dest} 에 저장되며 이 Windows 사용자만 쓰는 폴더입니다.`;
    if (existsSync(dest)) {
      if (!(await confirm('KIS 설정 가져오기', `${dest} 가 이미 있습니다. 라즈베리파이의 파일로 덮어쓸까요?`, detail, '덮어쓰기'))) return { ok: false, cancelled: true };
    } else if (!(await confirm('KIS 설정 가져오기', '라즈베리파이의 KIS 설정(kis_devlp.yaml)을 이 PC로 복사합니다.', detail, '복사'))) {
      return { ok: false, cancelled: true };
    }
    mkdirSync(dir, { recursive: true });
    writeFileSync(dest, buf);
    return { ok: true, path: dest };
  }

  const wrap = (fn: (...a: never[]) => Promise<unknown>) => async (_e: unknown, ...a: unknown[]) => {
    try {
      return await (fn as (...x: unknown[]) => Promise<unknown>)(...a);
    } catch (e) {
      return { ok: false, error: errMsg(e) };
    }
  };
  ipcMain.handle('peer:info', () => ({ kind: peerKind(), label: peerLabel() }));
  ipcMain.handle('peer:status', wrap(peerStatus));
  ipcMain.handle(
    'peer:role',
    // sid [2026-12-13] (Codex 35th re-review): the other host's connection the screen's status was read on (peer:status sid)
    wrap(async (role?: 'primary' | 'standby', sid?: string) => {
      const shownSid = typeof sid === 'string' && sid ? sid : undefined;
      // (Codex 36th re-review) a role write without the connection the screen read the other host on is not sent
      if (role && shownSid === undefined) return { ok: false, error: `${peerLabel()} 상태를 먼저 확인하세요 (상태를 읽은 연결이 없어 역할을 바꾸지 않았습니다).` };
      if (role) {
        passed = null; // [2026-12-01] roles change: the next start checks the other host again
        if (role === 'primary') {
          if (busyCount) return { ok: false, error: '다른 역할 변경이 진행 중입니다.' };
          // (connection pinning) both hosts' connections the confirmation is about (Codex 32nd re-review: the other host's too -
          // it is connected before the dialog; its writes, the read after a lost answer and the undo stay on these)
          const selfPin = selfClient().sessionId();
          const pc0 = await peerClient();
          if (!pc0.client) return { ok: false, error: pc0.reason };
          const peerPin = pc0.client.sessionId();
          if (shownSid !== undefined && peerPin !== shownSid) return { ok: false, error: `${peerLabel()} 상태를 읽은 뒤 연결이 바뀌었습니다. 다시 확인하세요.` };
          const go = await confirm(
            '역할 변경',
            `${peerLabel()}를 primary 로, 이 호스트를 standby 로 바꿉니다.`,
            'primary 호스트는 r003을 실행할 수 있고 틱 수집기를 띄웁니다. 두 호스트가 동시에 primary 가 되지 않도록 이 호스트를 먼저 standby 로 바꿉니다 (이 호스트의 r003이 실행 중이면 거부).',
            '변경',
          );
          if (!go) return { ok: false, cancelled: true };
          busyCount++;
          try {
            // both hosts pinned for the whole switch (connect refuses to change the run mode while busy())
            const self = selfClient();
            const label = peerLabel();
            const pc = await peerClient();
            if (!pc.client) return { ok: false, error: pc.reason };
            const peer = pc.client;
            // (Codex 33rd re-review) both connections are the ones the dialog was about - else nothing is written on either host
            const bothMoved = () => (self.sessionId() !== selfPin || peer.sessionId() !== peerPin ? `연결이 바뀌어 역할을 바꾸지 않았습니다 (명령 안 보냄).` : null);
            const moved0 = bothMoved();
            if (moved0) return { ok: false, error: moved0 };
            // roles stay exclusive: this host first (r016 refuses while its r003 runs), then the other one
            const s = await setRoleOn(self, 'standby', '이 호스트', { pin: selfPin, guard: bothMoved });
            if (!s.ok && !s.oldServer) return { ok: false, error: `이 호스트를 standby 로 바꾸지 못했습니다: ${s.error}` };
            // (Codex 34th re-review) both connections also when each write leaves its queue
            const p = await setRoleOn(peer, 'primary', label, { pin: peerPin, guard: bothMoved });
            if (p.ok) return p;
            // the answer may be lost although the switch happened: undo only when the other host is confirmed NOT primary
            // (a read over another connection of it proves nothing - unknown)
            let peerRole: string | undefined;
            try {
              const g = peer.sessionId() === peerPin ? await peer.run<RoleInfo>(['role', 'get']) : null;
              peerRole = g && g.ok && peer.sessionId() === peerPin ? g.data?.role : undefined;
            } catch {
              peerRole = undefined;
            }
            if (peerRole === 'primary') return { ok: true, data: null };
            if (peerRole === 'standby' && s.ok) {
              const u = await setRoleOn(self, 'primary', '이 호스트', { pin: selfPin, guard: bothMoved });
              // (Codex 32nd re-review) the undo's own failure is reported: both hosts may be standby now
              if (!u.ok) return { ok: false, error: `${label}를 primary 로 바꾸지 못했고(${p.error}) 이 호스트를 primary 로 되돌리지도 못했습니다(${u.error}). 두 호스트가 모두 standby 일 수 있습니다 - 역할을 확인하세요.` };
            } else if (peerRole === undefined) {
              // this host was switched to standby and the other host's role is not known (a refused / lost write) - a partial switch
              return { ok: false, error: `${label} 결과를 확인하지 못했습니다 (${p.error}). 이 호스트는 standby 로 두었습니다 - ${label} 역할을 확인하세요.` };
            }
            return p;
          } finally {
            busyCount--;
          }
        }
        return setPeerRole(role, shownSid !== undefined ? { pin: shownSid } : {});
      }
      const pc = await peerClient();
      if (!pc.client) return { ok: false, error: pc.reason };
      const r = await pc.client.run<RoleInfo>(['role', 'get']);
      return { ok: r.ok, error: r.error, data: r.data };
    }),
  );
  ipcMain.handle(
    'peer:stop',
    wrap(async () => {
      const pc = await peerClient();
      if (!pc.client) return { ok: false, error: pc.reason };
      if (!(await confirm('r003 정지', `${peerLabel()}의 r003을 정지합니다.`, '장중이면 정지된 동안 그쪽 보유 종목의 매도 조건 평가가 중단됩니다.', '정지'))) {
        return { ok: false, cancelled: true };
      }
      const r = await pc.client.run(['stop'], { timeoutMs: R016_SERVICE_TIMEOUT });
      if (!r.ok) return { ok: false, error: r.error, data: r.data };
      // (Codex 19th re-review) the command working is not the bot stopping: read the other host's status after it (a transitional
      // unit is read again for a while); an r003 outside its service is left by a systemd stop
      const until = Date.now() + PEER_STOP_SETTLE_MS;
      let after: R016Status | null = null;
      // [2026-12-13] (Codex 20th re-review) every read is bounded by what is left of the settle time (a slow / hung status read
      // used to hold the result past it), and no sleep runs past it
      for (;;) {
        const rest = until - Date.now();
        if (rest <= 0) break;
        try {
          // (Codex 22nd re-review) the absolute deadline: a read still queued past it is not run at all
          const s = await Promise.race([pc.client.run<R016Status>(['status'], { deadline: until }), sleep(rest).then(() => null)]);
          // (Codex 23rd re-review) an answer processed past the deadline is not the stop's proof
          after = s && s.ok && s.data && Date.now() < until ? s.data : null;
        } catch {
          after = null;
        }
        const st = after?.service?.active_state;
        const moving = st === 'activating' || st === 'deactivating' || after?.service?.sub_state === 'auto-restart';
        if (!moving || Date.now() >= until) break;
        await sleep(Math.min(1000, Math.max(0, until - Date.now())));
      }
      const left = stopOutcome(after);
      if (left === 'still_running') {
        const ext = after?.external_r003?.length || 0;
        return { ok: false, error: `${peerLabel()} r003 정지 요청은 보냈지만 아직 실행 중입니다${ext ? ` (서비스 밖 r003 ${ext}개 - 그쪽에서 직접 종료해야 합니다)` : ''}.`, data: r.data };
      }
      return { ok: true, data: r.data, ...(left === 'unknown' ? { stopUnconfirmed: true } : {}) };
    }),
  );
  ipcMain.handle(
    'peer:doctor',
    wrap(async () => {
      const pc = await peerClient();
      if (!pc.client) return { ok: false, error: pc.reason };
      const r = await pc.client.run<DoctorReport>(['doctor']);
      return { ok: !!r.data, error: r.data ? undefined : r.error, data: r.data };
    }),
  );
  ipcMain.handle(
    'peer:syncWatchlist',
    wrap(async () => {
      const pc0 = await peerClient(); // (connection pinning) the connection the confirmation is about
      if (!pc0.client) return { ok: false, error: pc0.reason };
      const dst = pc0.client.sessionId();
      const src = selfClient().sessionId();
      if (!(await confirm('감시목록 보내기', `이 호스트의 감시목록을 ${peerLabel()}로 복사합니다.`, `${peerLabel()}의 기존 파일은 watchlist_backup/에 백업됩니다.`, '보내기'))) {
        return { ok: false, cancelled: true };
      }
      return syncWatchlist({ src, dst });
    }),
  );
  ipcMain.handle('peer:importKis', wrap(importKisConfig));

  /** [2026-12-01] a role was changed elsewhere in the app (ctl:role on this host): check the other host again next time */
  const forgetGuard = () => {
    passed = null;
  };
  return { guardStart, forgetGuard, peerStatus, syncWatchlist, peerLabel, busy: () => busyCount > 0 };
}
