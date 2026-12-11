/*
 * Update log
 * - [2026-12-12] type=test - Unit tests for priceAlerts (#7), shortcuts (#10), and layoutPresets (#8)
 */

import { describe, expect, it } from 'vitest';
import { readdirSync, readFileSync, statSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { evaluatePriceAlerts, normalizePriceAlerts } from '../src/shared/priceAlerts';
import { matchShortcut } from '../src/shared/shortcuts';
import { builtInPresets, normalizeCustomPresets, PRESET_MAX } from '../src/shared/layoutPresets';

function collectTsFiles(dir: string): string[] {
  const out: string[] = [];
  for (const name of readdirSync(dir)) {
    const full = join(dir, name);
    if (statSync(full).isDirectory()) out.push(...collectTsFiles(full));
    else if (name.endsWith('.ts') || name.endsWith('.tsx')) out.push(full);
  }
  return out;
}

describe('IPC handler uniqueness', () => {
  it('registers every ipcMain.handle channel at most once across AutoBotHtsH/src', () => {
    const srcRoot = resolve(__dirname, '../src');
    const seen = new Map<string, string>();
    const dups: string[] = [];
    const pat = /ipcMain\.handle\(\s*['"]([^'"]+)['"]/g;
    for (const file of collectTsFiles(srcRoot)) {
      const text = readFileSync(file, 'utf8');
      for (const m of text.matchAll(pat)) {
        const ch = m[1];
        if (seen.has(ch)) dups.push(`${ch}: ${seen.get(ch)} & ${file}`);
        else seen.set(ch, file);
      }
    }
    expect(dups).toEqual([]);
  });
});

describe('priceAlerts', () => {
  it('normalizes rules and evaluates above / below one-shot triggers', () => {
    const raw = [
      { id: '1', code: '005930', name: '삼성전자', dir: 'above', target: 75000, enabled: true, createdAt: 10 },
      { id: '2', code: '000660', name: 'SK하이닉스', dir: 'below', target: 190000, enabled: true, createdAt: 20 },
      { id: 'bad', code: '123', target: -5 },
    ];
    const rules = normalizePriceAlerts(raw);
    expect(rules).toHaveLength(2);

    const miss = evaluatePriceAlerts(rules, { '005930': 74900, '000660': 191000 }, 1000);
    expect(miss.triggered).toEqual([]);
    expect(miss.changed).toBe(false);

    const hit = evaluatePriceAlerts(rules, { '005930': 75000, '000660': 189000 }, 2000);
    expect(hit.changed).toBe(true);
    expect(hit.triggered).toHaveLength(2);
    expect(hit.next.every((r) => !r.enabled && r.triggeredAt === 2000)).toBe(true);

    // already triggered rules never fire again
    const second = evaluatePriceAlerts(hit.next, { '005930': 80000, '000660': 180000 }, 3000);
    expect(second.triggered).toEqual([]);
    expect(second.changed).toBe(false);
  });
});

describe('shortcuts', () => {
  it('maps navigation shortcuts only when focus is outside input elements', () => {
    expect(matchShortcut({ key: 'k', ctrlKey: true, altKey: false, metaKey: false, shiftKey: false, inInput: false })).toBe('focusSearch');
    expect(matchShortcut({ key: 'k', ctrlKey: true, altKey: false, metaKey: false, shiftKey: false, inInput: true })).toBeNull();
    expect(matchShortcut({ key: '1', ctrlKey: false, altKey: true, metaKey: false, shiftKey: false, inInput: false })).toBe('win:chart');
    expect(matchShortcut({ key: '5', ctrlKey: false, altKey: true, metaKey: false, shiftKey: false, inInput: false })).toBe('bot:control');
    expect(matchShortcut({ key: 'Enter', ctrlKey: true, altKey: false, metaKey: false, shiftKey: false, inInput: false })).toBeNull();
  });
});

describe('layoutPresets', () => {
  it('generates valid built-in presets scaled to area and normalizes custom presets', () => {
    const builtIns = builtInPresets({ w: 1600, h: 900 });
    expect(builtIns).toHaveLength(3);
    expect(builtIns.every((p) => p.builtIn && p.wins.length >= 3)).toBe(true);

    const customInput = Array.from({ length: PRESET_MAX + 3 }, (_, i) => ({
      id: `p${i}`,
      name: `내 레이아웃 ${i}`,
      wins: [{ type: 'chart', x: 0, y: 0, w: 700, h: 500, link: 1 }],
    }));
    const norm = normalizeCustomPresets([...customInput, { id: 'empty', name: '빈것', wins: [] }]);
    expect(norm).toHaveLength(PRESET_MAX);
  });
});
