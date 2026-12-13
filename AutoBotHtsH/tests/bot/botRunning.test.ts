/*
 * Update log
 * - [2026-12-13] type=test - (Codex 21st re-review) startOutcome: active = running (an older server without running too), auto-restart /
 *   activating / not readable = unknown, inactive / failed = stopped
 * - [2026-12-13] type=test - (Codex 19th re-review) stopOutcome needs proof for stopped (partial status / unit not readable / unknown
 *   state = not known), auto-restart = up
 * - [2026-12-13] type=test - (Codex 18th re-review) runEmergencyStop always stops (nothing to lock / lock failure / lock throws) and
 *   says each part; emergencyLockChanges; emergencyLockText with only rejected keys; stopOutcome / knownStopped; watchlistRestartNote
 * - [2026-12-13] type=test - (Codex 17th re-review) emergencyLockText: locked / refused / failed per key
 * - [2026-12-13] type=test - (Codex 15th re-review) serviceButtons / exitAfterStart with the caller's reading, peerDecision with a
 *   status without its running field, botAlertBase over a status-less gap (same host / another host / unknown host); the source
 *   scan also catches s / cur / after / self / peer / prev / next receivers, `status()?.running`, destructuring and ['running'],
 *   and allows only `=== false` / `!== false` / typeof (a line kept on purpose carries "bot-running-read:")
 * - [2026-12-13] type=test - (Codex 14th re-review) every screen reads the bot with botRunningOf: botSummary / the stop alert /
 *   runStartMs with a status without its running field, and a source scan so no call site goes back to "!!status.running"
 */
import { readdirSync, readFileSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { botAlertBase, detectBotStatusAlerts } from '../../src/bot/shared/botAlerts';
import {
  botSummary,
  emergencyLockChanges,
  emergencyLockText,
  exitAfterStart,
  knownStopped,
  peerDecision,
  runEmergencyStop,
  serviceButtons,
  startOutcome,
  stopOutcome,
  watchlistRestartNote,
  type ControlState,
} from '../../src/bot/shared/control';
import { runStartMs } from '../../src/bot/shared/methodUnits';
import { botRunningOf } from '../../src/bot/shared/strategy';

const m = (v: string, running: string | null = v) => ({ effective: v, running, pending: false });
const modes = { strategy: m('normal'), ruleBuy: m('false'), rulePaperMode: m('paper'), paper: m('paper'), paperLogOnly: m('false'), edgeLive: m('false'), vwapMode: m('off'), vwapLive: m('false'), autoSell: m('all') };
const ctl = (status: object | null, extra: object = {}) => ({ busy: null, ...modes, ...extra, status }) as unknown as ControlState;
const none = Object.fromEntries(Object.entries(modes).map(([k, v]) => [k, { ...v, running: null }]));
const host = (hostname: string) => ({ platform: 'linux', hostname, backend: 'systemd', role: { role: 'primary', set: true }, runtime_root: 'x' });

describe('[2026-12-13] one reading of the bot on every screen', () => {
  it('botSummary: without a service state the caller\'s reading; with one the service state (as before)', () => {
    const noRun = { external_r003: [] } as never;
    expect(botSummary(noRun, true)).toBe('running');
    expect(botSummary(noRun, null)).toBe('unknown');
    expect(botSummary(noRun, false)).toBe('stopped');
    expect(botSummary(noRun)).toBe('stopped');                       // no argument: as before
    expect(botSummary({ service: { active_state: 'inactive' }, external_r003: [] } as never, true)).toBe('stopped');
    expect(botSummary({ service: { active_state: 'active' }, external_r003: [] } as never, null)).toBe('running');
    expect(botSummary(null, true)).toBe('unknown');
    const c = ctl({ dry_run: true });
    expect(botSummary(c.status, botRunningOf(c))).toBe('running');
  });
  it('the stop alert: a previous status without its running field (running values reported) then stopped', () => {
    const prev = ctl({ service: { main_pid: 1 }, external_r003: [] });
    const next = ctl({ running: false, service: {}, external_r003: [] });
    expect(botRunningOf(prev)).toBe(true);
    expect(detectBotStatusAlerts(prev, next, 50_000).map((a) => a.kind)).toEqual(['botStop']);
    expect(detectBotStatusAlerts(ctl({ external_r003: [] }, none), next, 50_000)).toEqual([]);   // not known before: no alert
  });
  it('runStartMs: a status without its running field gives its snapshot start; stopped gives 0', () => {
    const snap = { snapshot: { started_at: '2026-12-14T09:00:00' } };
    expect(runStartMs(snap as never)).toBeGreaterThan(0);
    expect(runStartMs({ running: false, ...snap } as never)).toBe(0);
    expect(runStartMs(undefined)).toBe(0);
  });
});

describe('[2026-12-13] Codex 15th re-review: buttons / start check / other host / alert base', () => {
  it('serviceButtons: a running bot without its running field cannot be started; without a service state it can be stopped', () => {
    const active = { service: { available: true, active_state: 'active' }, external_r003: [] } as never;
    expect(serviceButtons(active, false, true)).toMatchObject({ start: false, stop: true, restart: true, startReason: '이미 실행 중입니다' });
    expect(serviceButtons(active, false).start).toBe(true);           // no reading given: status.running as before
    const noService = { external_r003: [] } as never;
    expect(serviceButtons(noService, false, true)).toMatchObject({ start: false, stop: true, restart: true });
    expect(serviceButtons(noService, false, false)).toMatchObject({ start: true, stop: false, restart: false });
    expect(serviceButtons(noService, false, null)).toMatchObject({ start: true, stop: false, restart: false });
    expect(serviceButtons(noService, true, true)).toMatchObject({ start: false, stop: false, restart: false });   // busy
    // (Codex 16th re-review) no service state + an r003 outside the service / no service: not through the service buttons
    expect(serviceButtons({ external_r003: [{ pid: 9 }] } as never, false, true)).toMatchObject({ start: false, stop: false, restart: false });
    expect(serviceButtons({ service: { available: false }, external_r003: [] } as never, false, true)).toMatchObject({ stop: false, restart: false });
    const procExt = { service: { backend: 'process' }, external_r003: [{ pid: 9 }] } as never;
    expect(serviceButtons(procExt, false, true).stop).toBe(true);      // Windows: the supervisor's stop ends an outside r003 (as before)
  });
  it('exitAfterStart: an exit written after the start is not reported while the bot is read as running', () => {
    const before = { generated_at: '2026-12-14T09:00:00' } as never;
    const after = { generated_at: '2026-12-14T09:00:20', last_exit: { at: '2026-12-14T09:00:10', reason: 'closed_day' } } as never;
    expect(exitAfterStart(before, after, true)).toBeNull();
    expect(exitAfterStart(before, after, null)).not.toBeNull();       // not known: as a status without the field before
    expect(exitAfterStart(before, after, false)).not.toBeNull();
    expect(exitAfterStart(before, after)).not.toBeNull();             // no reading given: as before
    expect(exitAfterStart(before, { ...(after as object), running: true } as never)).toBeNull();
  });
  it('peerDecision: the other host\'s status without its running field is asked about, not taken as stopped', () => {
    const base = { external_r003: [], host: host('pi') };
    expect(peerDecision(base as never, undefined, 'Pi').action).toBe('ask');
    expect(peerDecision({ ...base, running: true } as never, undefined, 'Pi').action).toBe('refuse');
    expect(peerDecision({ ...base, running: false } as never, undefined, 'Pi').action).toBe('standby');
  });
  it('botAlertBase: running -> (no status) -> stopped on the same host alerts; another host / an unknown host does not', () => {
    const run = ctl({ running: true, service: { main_pid: 7 }, external_r003: [], host: host('pi') });
    const gap = ctl(null, none);
    const base = botAlertBase(run, gap);
    expect(base).toBe(run);                                           // the last status of a known host is kept
    const stoppedSame = ctl({ running: false, service: {}, external_r003: [], host: host('pi') });
    expect(detectBotStatusAlerts(base, stoppedSame, 50_000).map((a) => a.kind)).toEqual(['botStop']);
    const stoppedOther = ctl({ running: false, service: {}, external_r003: [], host: host('pc') });
    expect(detectBotStatusAlerts(base, stoppedOther, 50_000)).toEqual([]);
    const runNoHost = ctl({ running: true, service: {}, external_r003: [] });
    expect(botAlertBase(runNoHost, gap)).toBe(gap);                   // unknown host: the gap resets the base (as before)
    expect(botAlertBase(run, stoppedSame)).toBe(stoppedSame);
    // (Codex 16th re-review) a stopped status without host info, or of a host of the same name elsewhere, does not alert
    const stoppedNoHost = ctl({ running: false, service: {}, external_r003: [] });
    expect(detectBotStatusAlerts(base, stoppedNoHost, 50_000)).toEqual([]);
    const sameNameWin = ctl({ running: false, service: {}, external_r003: [], host: { ...host('pi'), platform: 'windows', backend: 'process', runtime_root: 'D:/r' } });
    expect(detectBotStatusAlerts(base, sameNameWin, 50_000)).toEqual([]);
    // a base without host info compares as before (no host check)
    expect(detectBotStatusAlerts(runNoHost, stoppedSame, 50_000).map((a) => a.kind)).toEqual(['botStop']);
  });
});

describe('[2026-12-13] Codex 17th re-review: the emergency stop lock result per key', () => {
  it('emergencyLockText: locked / refused with the reason / failed - an older server may store some keys and refuse another', () => {
    expect(emergencyLockText({ ok: true, data: { accepted: { RULE_LIVE_BUY: false, EDGE_LIVE_ORDERS: false }, rejected: {} } })).toBe('신규 실전 매수 잠금 완료 RULE_LIVE_BUY, EDGE_LIVE_ORDERS');
    const partial = emergencyLockText({ ok: false, error: 'rejected', data: { accepted: { RULE_LIVE_BUY: false }, rejected: { VWAP_LIVE_ORDERS: 'unknown key' } } });
    expect(partial).toBe('신규 실전 매수 잠금 완료 RULE_LIVE_BUY · 거부 VWAP_LIVE_ORDERS (unknown key)');
    expect(emergencyLockText({ ok: false, error: '연결 끊김' })).toBe('신규 실전 매수 잠금 실패 (연결 끊김)');
    expect(emergencyLockText({ ok: true })).toBe('신규 실전 매수 잠금 완료');
  });
});

describe('[2026-12-13] Codex 18th re-review: the emergency stop flow / the stop outcome / the watch-list restart note', () => {
  const api = (o: { set?: () => Promise<unknown>; stop?: () => Promise<unknown> } = {}) => {
    const calls: string[] = [];
    return {
      calls,
      api: {
        set: async () => (calls.push('set'), (o.set ? o.set() : { ok: true, data: { accepted: { RULE_LIVE_BUY: false }, rejected: {} } })) as never,
        stop: async () => (calls.push('stop'), (o.stop ? o.stop() : { ok: true })) as never,
      },
    };
  };
  it('runEmergencyStop: the stop is always sent - nothing to lock, a lock failure, a lock that throws', async () => {
    const a = api();
    expect(await runEmergencyStop(a.api, {})).toBe('비상 정지: 신규 실전 매수 스위치는 이미 모두 꺼짐 · r003 정지 확인. 미체결 주문은 주문 창에서 확인하세요.');
    expect(a.calls).toEqual(['stop']);
    const b = api({ set: async () => ({ ok: false, error: '쓰기 실패' }) });
    expect(await runEmergencyStop(b.api, { RULE_LIVE_BUY: false })).toContain('잠금 실패 (쓰기 실패) · r003 정지 확인');
    expect(b.calls).toEqual(['set', 'stop']);
    const c = api({ set: async () => Promise.reject(new Error('IPC 끊김')) });
    expect(await runEmergencyStop(c.api, { RULE_LIVE_BUY: false })).toContain('잠금 실패 (IPC 끊김) · r003 정지 확인');
    expect(c.calls).toEqual(['set', 'stop']);
  });
  it('runEmergencyStop: a cancelled / failed / unconfirmed stop is said next to the lock result', async () => {
    expect(await runEmergencyStop(api({ stop: async () => ({ ok: false, cancelled: true }) }).api, { X: false })).toContain('잠금 완료 RULE_LIVE_BUY · r003 정지는 취소됨');
    expect(await runEmergencyStop(api({ stop: async () => ({ ok: false, error: '아직 실행 중' }) }).api, { X: false })).toContain('잠금 완료 RULE_LIVE_BUY · r003 정지 실패: 아직 실행 중');
    expect(await runEmergencyStop(api({ stop: async () => ({ ok: true, stopUnconfirmed: true }) }).api, {})).toContain('정지 요청은 보냄 - 상태로 정지를 확인하지 못함');
    expect(await runEmergencyStop(api({ stop: async () => Promise.reject(new Error('timeout')) }).api, {})).toContain('r003 정지 실패: timeout');
  });
  it('emergencyLockChanges: on or not read -> off (unread marked); off and read -> left alone', () => {
    expect(emergencyLockChanges([{ key: 'A', on: true, read: true }, { key: 'B', on: false, read: false }, { key: 'C', on: false, read: true }])).toEqual({
      changes: { A: false, B: false },
      names: ['A', 'B(확인 안 됨)'],
    });
  });
  it('emergencyLockText: ok true with only rejected keys says the refusal', () => {
    expect(emergencyLockText({ ok: true, data: { accepted: {}, rejected: { VWAP_LIVE_ORDERS: 'unknown key' } } })).toBe('신규 실전 매수 거부 VWAP_LIVE_ORDERS (unknown key)');
  });
  it('startOutcome: active = running; transitional / auto-restart / unreadable = unknown; down = stopped (Codex 21st)', () => {
    const svc = (active_state: string, x: Record<string, unknown> = {}) => ({ service: { available: true, active_state, ...x } });
    expect(startOutcome({ ...svc('active'), running: true } as never)).toBe('running');
    expect(startOutcome(svc('active') as never)).toBe('running');
    expect(startOutcome({ ...svc('active', { sub_state: 'auto-restart' }), running: true } as never)).toBe('unknown');
    expect(startOutcome({ ...svc('activating'), running: true } as never)).toBe('unknown');
    expect(startOutcome({ ...svc('active', { available: false }), running: true } as never)).toBe('unknown');
    expect(startOutcome({ ...svc('failed'), running: false } as never)).toBe('stopped');
    expect(startOutcome(null)).toBe('unknown');
  });
  it('stopOutcome / knownStopped: an r003 outside the service or a unit still up is still running; no status is not known', () => {
    const down = { running: false, service: { active_state: 'inactive' }, external_r003: [] };
    expect(stopOutcome(down as never)).toBe('stopped');
    expect(stopOutcome({ ...down, external_r003: [{ pid: 9 }] } as never)).toBe('still_running');
    expect(stopOutcome({ ...down, service: { active_state: 'deactivating' } } as never)).toBe('still_running');
    expect(stopOutcome({ ...down, running: true } as never)).toBe('still_running');
    expect(stopOutcome(null)).toBe('unknown');
    expect(knownStopped(down as never)).toBe(true);
    expect(knownStopped({ ...down, external_r003: [{ pid: 9 }] } as never)).toBe(false);
    expect(knownStopped({ service: { active_state: 'inactive' }, external_r003: [] } as never)).toBe(false);   // no running field
    expect(knownStopped(null)).toBe(false);
    // (Codex 19th re-review) stopped needs proof; auto-restart is up
    expect(stopOutcome({ ...down, service: { active_state: 'failed' } } as never)).toBe('stopped');
    expect(stopOutcome({ ...down, service: { active_state: 'inactive', sub_state: 'auto-restart' } } as never)).toBe('still_running');
    expect(stopOutcome({ service: { active_state: 'inactive' }, external_r003: [] } as never)).toBe('unknown');      // no running field
    expect(stopOutcome({ ...down, service: { available: false } } as never)).toBe('unknown');                      // the unit not readable
    expect(stopOutcome({ running: false, external_r003: [] } as never)).toBe('unknown');                            // no service state
    expect(stopOutcome({ ...down, service: { active_state: 'reloading' } } as never)).toBe('unknown');            // an unknown state
    expect(knownStopped({ running: false, external_r003: [] } as never)).toBe(false);
  });
  it('watchlistRestartNote: each r003Restart result has its own line', () => {
    expect(watchlistRestartNote('unknown')).toContain('상태를 읽지 못해 재시작하지 않았습니다');
    expect(watchlistRestartNote('failed', 'guard')).toContain('재시작에 실패했습니다: guard');
    expect(watchlistRestartNote('started')).toContain('재시작해');
    expect(watchlistRestartNote('unconfirmed')).toContain('실행을 확인하지 못했습니다'); // (Codex 20th)
    expect(watchlistRestartNote('not_running')).toContain('실행 중이 아니라');
    expect(watchlistRestartNote(undefined)).toBe('r003 재시작 후 반영됩니다.');
  });
});

describe('[2026-12-13] Codex 16th re-review: right after a service verb only the fresh status proves a run', () => {
  it('botRunningOf({ status }) ignores running values of a stopped run: a status without its running field is not known', () => {
    expect(botRunningOf({ status: { external_r003: [] } as never })).toBeNull();
    expect(botRunningOf({ status: { running: true } as never })).toBe(true);
    expect(botRunningOf({ status: { running: false } as never })).toBe(false);
    // the same status beside a stopped run's values would read as running - the main process does not pass them after a verb
    expect(botRunningOf(ctl({ external_r003: [] }))).toBe(true);
  });
});

describe('[2026-12-13] source scan: no call site reads the bot status for truthiness', () => {
  it('every read of a status running field is botRunningOf / === false / !== false / typeof, or marked bot-running-read:', () => {
    const root = join(__dirname, '..', '..', 'src', 'bot');
    const files: string[] = [];
    const walk = (d: string) => {
      for (const n of readdirSync(d)) {
        const p = join(d, n);
        if (statSync(p).isDirectory()) walk(p);
        else if (/\.(ts|tsx)$/.test(n)) files.push(p);
      }
    };
    walk(root);
    // receivers that hold an R016Status: status / st / s / cur / after / self / peer / prev / next, and status() calls
    const recv = /(?:\b(?:status|st|s|cur|after|self|peer|prev|next)|\bstatus\(\))\??\.running\b/g;
    const okAfter = /^\s*(?:===|!==)\s*false\b/;
    const destructure = /\{[^}]*\brunning\b[^}]*\}\s*=\s*[\w.?]*\b(?:status|st)\b/;
    const bracket = /\[\s*['"]running['"]\s*\]/;
    const hits: string[] = [];
    for (const f of files) {
      if (/CollectorView\.tsx$|[\\/]shared[\\/]strategy\.ts$/.test(f)) continue;     // the collector's own status / the reading itself
      readFileSync(f, 'utf-8').split(/\r?\n/).forEach((line, i) => {
        if (/^\s*(?:\*|\/\*)/.test(line) || line.includes('bot-running-read:')) return;
        const code = line.replace(/\/\/.*$/, '');
        let bad = destructure.test(code) || bracket.test(code);
        for (const mm of code.matchAll(recv)) {
          const before = code.slice(0, mm.index);
          const rest = code.slice((mm.index || 0) + mm[0].length);
          if (/typeof\s+$/.test(before) || okAfter.test(rest)) continue;
          bad = true;
        }
        if (bad) hits.push(`${f.slice(root.length + 1)}:${i + 1}: ${line.trim()}`);
      });
    }
    expect(hits).toEqual([]);
  });
});
