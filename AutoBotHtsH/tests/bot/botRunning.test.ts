/*
 * Update log
 * - [2026-12-13] type=test - (Codex 14th re-review) every screen reads the bot with botRunningOf: botSummary / the stop alert /
 *   runStartMs with a status without its running field, and a source scan so no call site goes back to "!!status.running"
 */
import { readdirSync, readFileSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { detectBotStatusAlerts } from '../../src/bot/shared/botAlerts';
import { botSummary, type ControlState } from '../../src/bot/shared/control';
import { runStartMs } from '../../src/bot/shared/methodUnits';
import { botRunningOf } from '../../src/bot/shared/strategy';

const m = (v: string, running: string | null = v) => ({ effective: v, running, pending: false });
const modes = { strategy: m('normal'), ruleBuy: m('false'), rulePaperMode: m('paper'), paper: m('paper'), paperLogOnly: m('false'), edgeLive: m('false'), vwapMode: m('off'), vwapLive: m('false'), autoSell: m('all') };
const ctl = (status: object | null, extra: object = {}) => ({ busy: null, ...modes, ...extra, status }) as unknown as ControlState;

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
    const none = Object.fromEntries(Object.entries(modes).map(([k, v]) => [k, { ...v, running: null }]));
    expect(detectBotStatusAlerts(ctl({ external_r003: [] }, none), next, 50_000)).toEqual([]);   // not known before: no alert
  });
  it('runStartMs: a status without its running field gives its snapshot start; stopped gives 0', () => {
    const snap = { snapshot: { started_at: '2026-12-14T09:00:00' } };
    expect(runStartMs(snap as never)).toBeGreaterThan(0);
    expect(runStartMs({ running: false, ...snap } as never)).toBe(0);
    expect(runStartMs(undefined)).toBe(0);
  });
  it('no call site reads the bot as "!!status.running" any more (a status without the field would be "stopped")', () => {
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
    // the bot status object read for truthiness: `status?.running`, `!!st.running`, `st ? !!st.running`, `.status?.running ?? null`
    const bad = /(?:\bstatus|\bst)\??\.running\b(?!\s*===)/;
    const hits: string[] = [];
    for (const f of files) {
      if (/CollectorView\.tsx$|[\\/]shared[\\/]strategy\.ts$/.test(f)) continue;     // the collector's own status / the reading itself
      readFileSync(f, 'utf-8').split(/\r?\n/).forEach((line, i) => {
        const code = line.replace(/\/\/.*$/, '');
        if (/^\s*(?:\*|\/\*)/.test(line) || !bad.test(code)) return;
        hits.push(`${f.slice(root.length + 1)}:${i + 1}: ${line.trim()}`);
      });
    }
    expect(hits).toEqual([]);
  });
});
