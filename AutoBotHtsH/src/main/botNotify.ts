/*
 * Update log
 * - [2026-12-22] type=feat - (user: 알림 히스토리) the alert history is stored (botAlertHistory.ts, survives a restart, 30 days /
 *   1000 items) instead of 80 in memory; clearHistory()
 * - [2026-12-15] type=feat - latestLiveSnapshot(now) for the profit alert (main/index.ts profitTick): only a snapshot of today (KST)
 *   received within LIVE_SNAPSHOT_MAX_AGE_MS (polling stops on a disconnect - an old one is not used)
 * - [2026-12-13] type=fix - (Codex 15th re-review) onControl keeps the base over a state without a status (botAlertBase): running ->
 *   (no status) -> stopped on the same host still alerts
 * - [2026-12-12] type=feat - Bot & order event notifier: opt-in desktop popups + optional KakaoTalk alerts with dedup & secret scrubbing (#3)
 */

import { app, BrowserWindow, screen, shell } from 'electron';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import type { ControlState } from '../bot/shared/control';
import type { Snapshot } from '../bot/shared/types';
import {
  DEFAULT_BOT_ALERT_CONFIG,
  botAlertBase,
  detectBotStatusAlerts,
  detectSnapshotAlerts,
  formatBotAlertKakao,
  normalizeBotAlertConfig,
  scrubBotAlertText,
  type BotAlertConfig,
  type BotAlertEvent,
} from '../bot/shared/botAlerts';
import type { PriceAlertRule } from '../shared/priceAlerts';
import { BotAlertHistory } from './botAlertHistory';
import type { KakaoTalk } from './reboundKakao';

const POPUP_W = 360;
const POPUP_H = 122;
const POPUP_GAP = 10;
const POPUP_MARGIN = 16;
const POPUP_MAX_OPEN = 3;
const POPUP_LIFE_MS = 10_000;
const SEEN_LIMIT = 800;

const LIVE_SNAPSHOT_MAX_AGE_MS = 90_000;
const kstYmd = (t: number) => new Date(t + 9 * 3600_000).toISOString().slice(0, 10).replace(/-/g, '');

const esc = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

export class BotNotifier {
  private cfg: BotAlertConfig;
  private cfgPath: string;
  private kakao: KakaoTalk;
  private log: (line: string) => void;
  private onOpen?: (code?: string) => void;
  private prevControl: ControlState | null = null;
  private prevSnapshot: Snapshot | null = null;
  private prevSnapshotAt = 0;
  private lossEnabled = true;
  private lossLimitKrw = 150_000;
  private seenKeys = new Set<string>();
  private history: BotAlertHistory;
  private popups = new Map<number, BrowserWindow>();

  constructor(opts: { kakao: KakaoTalk; log: (line: string) => void; onOpen?: (code?: string) => void }) {
    this.kakao = opts.kakao;
    this.log = opts.log;
    this.onOpen = opts.onOpen;
    this.cfgPath = join(app.getPath('userData'), 'bot-alerts.json');
    this.cfg = this.loadConfig();
    this.history = new BotAlertHistory(join(app.getPath('userData'), 'bot-alert-history.json'), this.log);
  }

  private loadConfig(): BotAlertConfig {
    try {
      if (!existsSync(this.cfgPath)) return { ...DEFAULT_BOT_ALERT_CONFIG, kinds: { ...DEFAULT_BOT_ALERT_CONFIG.kinds } };
      return normalizeBotAlertConfig(JSON.parse(readFileSync(this.cfgPath, 'utf8')));
    } catch {
      return { ...DEFAULT_BOT_ALERT_CONFIG, kinds: { ...DEFAULT_BOT_ALERT_CONFIG.kinds } };
    }
  }

  getConfig(): BotAlertConfig {
    return this.cfg;
  }

  saveConfig(raw: unknown): BotAlertConfig {
    this.cfg = normalizeBotAlertConfig(raw);
    try {
      mkdirSync(dirname(this.cfgPath), { recursive: true });
      writeFileSync(this.cfgPath, JSON.stringify(this.cfg, null, 2), 'utf8');
    } catch (e) {
      this.log(`[bot-alert] 설정 저장 실패: ${(e as Error).message}`);
    }
    return this.cfg;
  }

  setLossLimit(enabled: boolean, limitKrw: number): void {
    this.lossEnabled = !!enabled;
    this.lossLimitKrw = Number.isFinite(limitKrw) && limitKrw > 0 ? limitKrw : 0;
  }

  getHistory(): BotAlertEvent[] {
    return this.history.list();
  }

  clearHistory(): BotAlertEvent[] {
    this.history.clear();
    return this.history.list();
  }

  /** [2026-12-15] the last snapshot of a live session if it is of today (KST) and fresh - the profit alert watches its holdings */
  latestLiveSnapshot(now = Date.now()): Snapshot | null {
    const s = this.prevSnapshot;
    if (!s || now - this.prevSnapshotAt > LIVE_SNAPSHOT_MAX_AGE_MS || s.date !== kstYmd(now)) return null;
    return s;
  }

  onControl(next: ControlState): void {
    const prev = this.prevControl;
    this.prevControl = botAlertBase(prev, next);
    if (!this.cfg.enabled) return;
    const events = detectBotStatusAlerts(prev, next);
    for (const ev of events) void this.dispatch(ev);
  }

  onSnapshot(next: Snapshot, live: boolean): void {
    if (!live) {
      this.prevSnapshot = null;
      return;
    }
    const prev = this.prevSnapshot;
    this.prevSnapshot = next;
    this.prevSnapshotAt = Date.now();
    if (!this.cfg.enabled) return;
    const events = detectSnapshotAlerts(prev, next, {
      lossEnabled: this.lossEnabled,
      lossLimitKrw: this.lossLimitKrw,
    });
    for (const ev of events) void this.dispatch(ev);
  }

  async testAlert(): Promise<{ ok: boolean; error?: string }> {
    const ev: BotAlertEvent = {
      id: `test:${Date.now()}`,
      key: `test:${Date.now()}`,
      kind: 'tradeFill',
      at: Date.now(),
      code: '005930',
      title: '[테스트] 봇 · 주문 알림 확인',
      detail: '삼성전자 (가상) · 실시간 봇/체결 알림 테스트입니다.',
      severity: 'info',
    };
    this.recordHistory(ev);
    this.showPopup(ev); // test action always demonstrates popup locally
    if (this.cfg.kakao) {
      try {
        await this.kakao.send(formatBotAlertKakao(ev), 'https://m.stock.naver.com/domestic/stock/005930/total');
      } catch (e) {
        return { ok: false, error: (e as Error).message };
      }
    }
    return { ok: true };
  }

  /** External notifications (e.g. OrderWindow limit-fill alerts) routed through opt-in dedup + scrub pipeline. */
  notifyExternal(raw: BotAlertEvent): void {
    const ev: BotAlertEvent = {
      ...raw,
      title: scrubBotAlertText(raw.title),
      detail: scrubBotAlertText(raw.detail),
    };
    void this.dispatch(ev);
  }

  /** Target price alert (notification only - never places an order). */
  showPriceAlert(rule: PriceAlertRule, price: number): void {
    const dirKo = rule.dir === 'above' ? '이상' : '이하';
    const ev: BotAlertEvent = {
      id: `priceAlert:${rule.id}:${Date.now()}`,
      key: `priceAlert:${rule.id}:${rule.target}`,
      kind: 'tradeFill',
      at: Date.now(),
      code: rule.code,
      title: `[목표가 도달] ${rule.name || rule.code} ${price.toLocaleString('ko-KR')}원`,
      detail: `${rule.target.toLocaleString('ko-KR')}원 ${dirKo} 도달 · 알림 전용 (자동 주문 없음)`,
      severity: 'info',
    };
    this.recordHistory(ev);
    this.showPopup(ev);
    if (this.cfg.kakao) {
      const link = rule.code ? `https://m.stock.naver.com/domestic/stock/${rule.code}/total` : undefined;
      void this.kakao.send(formatBotAlertKakao(ev), link).catch((e) => {
        this.log(`[price-alert] 카카오 전송 실패: ${(e as Error).message}`);
      });
    }
  }

  private recordHistory(ev: BotAlertEvent): void {
    this.history.add(ev);
  }

  private async dispatch(ev: BotAlertEvent): Promise<void> {
    if (!this.cfg.enabled || !this.cfg.kinds[ev.kind]) return;
    if (this.seenKeys.has(ev.key)) return;
    this.seenKeys.add(ev.key);
    if (this.seenKeys.size > SEEN_LIMIT) {
      const first = this.seenKeys.values().next().value;
      if (first) this.seenKeys.delete(first);
    }
    this.recordHistory(ev);
    if (this.cfg.popup) this.showPopup(ev);
    if (this.cfg.kakao) {
      const link = ev.code ? `https://m.stock.naver.com/domestic/stock/${ev.code}/total` : undefined;
      void this.kakao.send(formatBotAlertKakao(ev), link).catch((e) => {
        this.log(`[bot-alert] 카카오 전송 실패: ${(e as Error).message}`);
      });
    }
  }

  private showPopup(ev: BotAlertEvent): void {
    let slot = 0;
    while (slot < POPUP_MAX_OPEN && this.popups.has(slot)) slot++;
    if (slot >= POPUP_MAX_OPEN) {
      this.popups.get(0)?.close();
      slot = 0;
    }
    const { width, height, x: wx, y: wy } = screen.getPrimaryDisplay().workArea;
    const w = new BrowserWindow({
      width: POPUP_W,
      height: POPUP_H,
      x: wx + width - POPUP_W - POPUP_MARGIN,
      y: wy + height - POPUP_H - POPUP_MARGIN - slot * (POPUP_H + POPUP_GAP),
      frame: false,
      resizable: false,
      minimizable: false,
      maximizable: false,
      alwaysOnTop: true,
      skipTaskbar: true,
      show: false,
      focusable: false,
      backgroundColor: '#16191e',
      webPreferences: { sandbox: true, contextIsolation: true, nodeIntegration: false, javascript: false },
    });
    this.popups.set(slot, w);
    w.on('closed', () => {
      if (this.popups.get(slot) === w) this.popups.delete(slot);
    });
    const timer = setTimeout(() => !w.isDestroyed() && w.close(), POPUP_LIFE_MS);
    w.on('closed', () => clearTimeout(timer));
    w.webContents.setWindowOpenHandler(() => ({ action: 'deny' }));
    w.webContents.on('will-navigate', (e, url) => {
      e.preventDefault();
      if (url.startsWith('botalert://open')) this.onOpen?.(ev.code);
      if (!w.isDestroyed()) w.close();
    });
    const badgeColor = ev.severity === 'error' ? '#e5484d' : ev.severity === 'warn' ? '#f5a524' : '#3e9bf4';
    const timeStr = new Date(ev.at).toLocaleTimeString('ko-KR', { hour12: false });
    const html = `<!doctype html><html><head><meta charset="utf-8"><style>
      *{box-sizing:border-box;margin:0;padding:0}
      html,body{height:100%;font-family:"Malgun Gothic",sans-serif;background:#16191e;color:#e7e9ee}
      body{border:1px solid #2d333d;border-left:4px solid ${badgeColor};border-radius:8px;padding:10px 12px;display:flex;flex-direction:column;justify-content:space-between;overflow:hidden}
      .top{display:flex;align-items:center;justify-content:space-between;gap:8px;font-size:11px;color:#9da5b4}
      .ttl{font-size:13.5px;font-weight:700;color:#f3f5f8;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
      .dtl{font-size:12px;color:#b8c0cc;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}
      .act{display:flex;justify-content:flex-end;gap:8px;font-size:11px}
      a{color:#58a6ff;text-decoration:none;padding:2px 6px;border-radius:4px}
      a:hover{background:#222730}
      a.dim{color:#9da5b4}
    </style></head><body>
      <div class="top"><span>AutoBotHtsH 봇 알림</span><span>${esc(timeStr)}</span></div>
      <div class="ttl">${esc(ev.title)}</div>
      <div class="dtl">${esc(ev.detail)}</div>
      <div class="act">
        <a href="botalert://open">앱 보기</a>
        <a class="dim" href="botalert://close">닫기</a>
      </div>
    </body></html>`;
    void w.loadURL(`data:text/html;charset=utf-8,${encodeURIComponent(html)}`);
    w.once('ready-to-show', () => {
      if (w.isDestroyed()) return;
      w.showInactive();
      if (this.cfg.sound) shell.beep();
    });
  }

  closeAll(): void {
    for (const w of this.popups.values()) {
      if (!w.isDestroyed()) w.close();
    }
    this.popups.clear();
  }
}
