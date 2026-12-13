/*
 * Update log
 * - [2026-12-13] type=test - (Codex 32nd re-review) connection identities: this PC's from the resolved paths (D:\Bot = D:/Bot = d:/bot/,
 *   an explicit default Python = none), the SSH one from the session's real target + remote root / Python; r016 read classification
 *   of `collector extra` / `collector prune`
 */
import { describe, expect, it, vi } from 'vitest';

vi.mock('electron', () => ({ app: { getAppPath: () => 'C:/app' }, safeStorage: { isEncryptionAvailable: () => false } }));
vi.mock('electron-store', () => ({
  default: class {
    store: Record<string, unknown>;
    constructor(o: { defaults?: Record<string, unknown> }) {
      this.store = { ...(o?.defaults || {}) };
    }
    get(k: string) {
      return this.store[k];
    }
    set(k: string, v: unknown) {
      this.store[k] = v;
    }
  },
}));

import { localSessionId, sshSessionId } from '../../src/bot/main/settings';
import { isR016Read } from '../../src/bot/main/control';
import type { Settings } from '../../src/bot/shared/types';

const st = (p: Partial<Settings>) => ({ localRoot: 'D:/Bot', localPython: '', remoteRoot: '/data/srv', pythonPath: '~/venv/bin/python', ...p }) as Settings;

describe('connection identities (Codex 32nd re-review)', () => {
  it('the same local paths spelled differently are one connection; another folder or Python is another', () => {
    const a = localSessionId(st({ localRoot: String.raw`D:\Bot` }));
    expect(localSessionId(st({ localRoot: 'D:/Bot/' }))).toBe(a);
    expect(localSessionId(st({ localRoot: 'D:/Bot', localPython: 'D:/Bot/venv/Scripts/python.exe' }))).toBe(a); // the default, written out
    if (process.platform === 'win32') expect(localSessionId(st({ localRoot: 'd:/bot' }))).toBe(a);
    expect(localSessionId(st({ localRoot: 'D:/Bot2' }))).not.toBe(a);
    expect(localSessionId(st({ localPython: 'C:/Python312/python.exe' }))).not.toBe(a);
  });
  it('SSH: the session number, its real target and the remote root / Python name the connection', () => {
    const t = JSON.stringify(['pi', 22, 'u', null]);
    const a = sshSessionId(3, t, st({}));
    expect(sshSessionId(3, t, st({}))).toBe(a);
    expect(sshSessionId(4, t, st({}))).not.toBe(a);
    expect(sshSessionId(3, JSON.stringify(['pi2', 22, 'u', null]), st({}))).not.toBe(a);
    expect(sshSessionId(3, t, st({ pythonPath: '/usr/bin/python3' }))).not.toBe(a);
    expect(sshSessionId(3, t, st({ remoteRoot: '/other' }))).not.toBe(a);
  });
  it('collector extra without --set and prune without --apply are reads', () => {
    expect(isR016Read(['collector', 'extra'])).toBe(true);
    expect(isR016Read(['collector', 'extra', '--set', '005930'])).toBe(false);
    expect(isR016Read(['collector', 'prune', '--keep-days', '60'])).toBe(true);
    expect(isR016Read(['collector', 'prune', '--keep-days', '60', '--apply'])).toBe(false);
  });
});
