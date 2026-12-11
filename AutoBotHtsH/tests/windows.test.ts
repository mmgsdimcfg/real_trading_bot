/*
 * Update log
 * - [2026-11-20] type=test - AutoBotHtsH: one window per kind (saved layouts keep the front window of each kind), only one auto view
 *   at a time (starting one stops the other; a saved-on auto view stays off when another started since)
 */

import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it, vi } from 'vitest';

// minimal browser globals for the renderer modules
const store = new Map<string, string>();
const listeners = new Map<string, Set<(e: Event) => void>>();
vi.stubGlobal('localStorage', { getItem: (k: string) => store.get(k) ?? null, setItem: (k: string, v: string) => store.set(k, v), removeItem: (k: string) => store.delete(k) });
vi.stubGlobal('window', {
  addEventListener: (t: string, h: (e: Event) => void) => (listeners.get(t) || listeners.set(t, new Set()).get(t)!).add(h),
  removeEventListener: (t: string, h: (e: Event) => void) => listeners.get(t)?.delete(h),
  dispatchEvent: (e: Event) => (listeners.get(e.type)?.forEach((h) => h(e)), true),
});
vi.stubGlobal('CustomEvent', class extends Event {
  detail: unknown;
  constructor(t: string, o?: { detail?: unknown }) {
    super(t);
    this.detail = o?.detail;
  }
});

const { onePerKind } = await import('../src/renderer/src/store');
const { frameStyle } = await import('../src/renderer/src/components/Workspace');
const { autoViewMayResume, autoViewStarted, onAutoViewStarted } = await import('../src/bot/renderer/src/components/AutoView');

describe('windows', () => {
  it('keeps the front window of each kind', () => {
    const w = (id: string, type: string, z: number) => ({ id, type, z }) as never;
    const out = onePerKind([w('a', 'watch', 1), w('b', 'chart', 2), w('c', 'watch', 5), w('d', 'bot-timeline', 3), w('e', 'bot-timeline', 1)]);
    expect(out.map((x: { id: string }) => x.id)).toEqual(['b', 'c', 'd']);
  });
});

describe('one auto view at a time', () => {
  it('stops the other one and remembers the last started', () => {
    let timelineOn = true;
    let watchOn = false;
    const offT = onAutoViewStarted('timeline', () => (timelineOn = false));
    const offW = onAutoViewStarted('watch', () => (watchOn = false));
    autoViewStarted('timeline');
    expect(timelineOn).toBe(true);
    watchOn = true;
    autoViewStarted('watch');
    expect(timelineOn).toBe(false);
    expect(watchOn).toBe(true);
    expect(autoViewMayResume('timeline')).toBe(false);
    expect(autoViewMayResume('watch')).toBe(true);
    offT();
    offW();
  });
});

describe('maximized MDI window framing', () => {
  it('uses CSS inset 0..0 for maximized windows and saved bounds otherwise', () => {
    expect(frameStyle({ max: true, z: 7 }, { x: 10, y: 20, w: 600, h: 400 })).toEqual({ left: 0, top: 0, right: 0, bottom: 0, zIndex: 7 });
    expect(frameStyle({ max: false, z: 4 }, { x: 10, y: 20, w: 600, h: 400 })).toEqual({ left: 10, top: 20, width: 600, height: 400, zIndex: 4 });
  });
  it('prevents accidental scroll-offset clipping on workspace and MDI shells', () => {
    const css = readFileSync(resolve(import.meta.dirname, '../src/renderer/src/styles.css'), 'utf8');
    expect(css).toMatch(/\.workspace\s*\{[^}]*overflow:\s*clip/);
    expect(css).toMatch(/\.mdi-win\s*\{[^}]*overflow:\s*clip/);
    expect(css).toMatch(/\.mdi-body\s*\{[^}]*overflow:\s*clip/);
    expect(css).toMatch(/\.mdi-title\s*\{[^}]*min-height:\s*28px/);
    expect(css).not.toMatch(/\.mdi-title\s*\{[^}]*(?<![-\w])height:\s*28px/);
  });
});
