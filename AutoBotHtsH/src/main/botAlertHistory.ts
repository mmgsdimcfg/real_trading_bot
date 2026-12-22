// Update log
// - [2026-12-22] type=feat (user 2026-12-22: 매수 알림이 계속 왔는데 히스토리가 없다 - 알림 저장해서 히스토리 보기) the bot / order
//   alerts that were sent (popup / KakaoTalk) are kept in %APPDATA%\<app>\bot-alert-history.json: newest first, at most
//   BOT_ALERT_HISTORY_MAX and BOT_ALERT_HISTORY_DAYS days, written to a temp file and renamed (a crash never leaves half a file).
//   They were kept only in memory (80, lost on restart) and the control tab read them once when it opened

import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { dirname } from 'node:path';
import { BOT_ALERT_KINDS, type BotAlertEvent } from '../bot/shared/botAlerts';

export const BOT_ALERT_HISTORY_MAX = 1000;
export const BOT_ALERT_HISTORY_DAYS = 30;

const SEVERITIES = new Set(['info', 'warn', 'error']);

/** a stored item read back: only well-formed events (a hand-edited / old file never breaks the list) */
function isEvent(x: unknown): x is BotAlertEvent {
  const e = x as BotAlertEvent;
  return !!e && typeof e.id === 'string' && typeof e.title === 'string' && typeof e.detail === 'string' && Number.isFinite(e.at)
    && (BOT_ALERT_KINDS as string[]).includes(e.kind) && SEVERITIES.has(e.severity);
}

/** newest first, at most `max` items, none older than `days` days */
export function pruneBotAlertHistory(items: BotAlertEvent[], now = Date.now(), max = BOT_ALERT_HISTORY_MAX, days = BOT_ALERT_HISTORY_DAYS): BotAlertEvent[] {
  const from = now - days * 86400_000;
  return items.filter((e) => e.at >= from).sort((a, b) => b.at - a.at).slice(0, max);
}

export class BotAlertHistory {
  private items: BotAlertEvent[];

  constructor(private file: string, private log: (line: string) => void = () => undefined, now = Date.now()) {
    let read: BotAlertEvent[] = [];
    try {
      if (existsSync(file)) {
        const v = JSON.parse(readFileSync(file, 'utf8').replace(/^\uFEFF/, '')) as unknown;
        read = Array.isArray(v) ? v.filter(isEvent) : [];
      }
    } catch (e) {
      this.log(`[bot-alert] 알림 기록 읽기 실패 (새로 시작): ${(e as Error).message}`);
    }
    this.items = pruneBotAlertHistory(read, now);
  }

  list(): BotAlertEvent[] {
    return this.items;
  }

  add(ev: BotAlertEvent, now = Date.now()): void {
    this.items = pruneBotAlertHistory([ev, ...this.items.filter((x) => x.id !== ev.id)], now);
    this.save();
  }

  clear(): void {
    this.items = [];
    this.save();
  }

  private save(): void {
    try {
      mkdirSync(dirname(this.file), { recursive: true });
      const tmp = `${this.file}.tmp`;
      writeFileSync(tmp, JSON.stringify(this.items), 'utf8');
      renameSync(tmp, this.file);
    } catch (e) {
      // kept in memory for this run
      this.log(`[bot-alert] 알림 기록 저장 실패: ${(e as Error).message}`);
    }
  }
}
