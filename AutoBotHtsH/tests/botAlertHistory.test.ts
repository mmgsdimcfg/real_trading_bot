/**
 * Update log
 * - [2026-12-22] type=test - (user: 봇 · 주문 알림 히스토리) the stored alert history: kept over a restart, newest first, 30 days /
 *   1000 items, a broken file starts empty, malformed items are dropped, clear empties the file
 */
import { mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { BOT_ALERT_HISTORY_MAX, BotAlertHistory, pruneBotAlertHistory } from '../src/main/botAlertHistory';
import type { BotAlertEvent } from '../src/bot/shared/botAlerts';

const NOW = Date.UTC(2026, 11, 22, 1, 0, 0);
const ev = (id: string, at: number, kind: BotAlertEvent['kind'] = 'tradeFill'): BotAlertEvent => ({
  id, key: id, kind, at, title: `[체결] ${id}`, detail: 'd', code: '005930', severity: 'info',
});
const dir = () => mkdtempSync(join(tmpdir(), 'botalerthist-'));

describe('bot alert history', () => {
  it('is kept over a restart, newest first', () => {
    const f = join(dir(), 'bot-alert-history.json');
    const a = new BotAlertHistory(f, () => undefined, NOW);
    a.add(ev('a', NOW - 2000), NOW);
    a.add(ev('b', NOW - 1000), NOW);
    a.add(ev('a', NOW - 2000), NOW);                       // the same event twice: once
    const b = new BotAlertHistory(f, () => undefined, NOW);
    expect(b.list().map((e) => e.id)).toEqual(['b', 'a']);
  });

  it('keeps 30 days and at most the cap', () => {
    const old = ev('old', NOW - 31 * 86400_000);
    expect(pruneBotAlertHistory([old, ev('new', NOW)], NOW).map((e) => e.id)).toEqual(['new']);
    const many = Array.from({ length: BOT_ALERT_HISTORY_MAX + 5 }, (_, i) => ev(`e${i}`, NOW - i));
    const kept = pruneBotAlertHistory(many, NOW);
    expect(kept).toHaveLength(BOT_ALERT_HISTORY_MAX);
    expect(kept[0].id).toBe('e0');
  });

  it('a broken file starts empty; malformed items are dropped; clear empties the file', () => {
    const d = dir();
    const bad = join(d, 'bad.json');
    writeFileSync(bad, '{not json', 'utf8');
    const logs: string[] = [];
    expect(new BotAlertHistory(bad, (l) => logs.push(l), NOW).list()).toEqual([]);
    expect(logs[0]).toContain('읽기 실패');
    const mixed = join(d, 'mixed.json');
    writeFileSync(mixed, JSON.stringify([ev('ok', NOW), { id: 'x' }, { ...ev('k', NOW), kind: 'nope' }, null]), 'utf8');
    const h = new BotAlertHistory(mixed, () => undefined, NOW);
    expect(h.list().map((e) => e.id)).toEqual(['ok']);
    h.clear();
    expect(JSON.parse(readFileSync(mixed, 'utf8'))).toEqual([]);
  });
});
