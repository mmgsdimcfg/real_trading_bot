/*
 * Update log
 * - [2026-12-24] type=feat owner=antigravity - Background news & disclosure watcher: polls watchlist tab + optional holdings,
 *   seeds silently on startup, analyzes new today/24h articles (rule + optional Gemini key encrypted with safeStorage), attaches
 *   live investor flow summary, stores 30-day alert history, shows always-on-top popups and optional KakaoTalk alerts
 */

import { app, BrowserWindow, safeStorage, screen, shell } from 'electron';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import type { MasterItem } from '../shared/kis';
import type { MarketBackend } from '../shared/market';
import {
  analyzeNewsRule,
  formatNewsAlertText,
  mergeNewsAlertConfig,
  NEWS_ALERT_DEFAULTS,
  sentimentLabel,
  summarizeFlow,
  type NewsAlertConfig,
  type NewsAlertItem,
  type NewsAnalysis,
  type NewsDetailResult,
  type NewsFeedResult,
  type NewsFlowSummary,
  type NewsItem,
  type NewsWatcherStatus,
} from '../shared/news';
import { tabCodes } from '../shared/rebound';
import { analyzeNewsWithGemini, fetchNewsBody, fetchStockNewsFeed, naverNewsSearchUrl } from './newsFeed';
import type { KakaoTalk } from './reboundKakao';
import { loadWatchFile } from './watchlist';

const HISTORY_MAX = 500;
const HISTORY_MAX_AGE_MS = 30 * 86400_000;
const POPUP_W = 390;
const POPUP_H = 196;
const POPUP_GAP = 10;
const POPUP_MARGIN = 16;
const POPUP_MAX_OPEN = 4;
const WATCH_MAX_CODES = 60;
const KST = 9 * 3600_000;

const newsDir = () => join(app.getPath('userData'), 'news');
const cfgPath = () => join(newsDir(), 'config.json');
const histPath = () => join(newsDir(), 'history.json');
const esc = (s: unknown) =>
  String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c] as string);
const maskKey = (k: string) => (k.length <= 8 ? '****' : `${k.slice(0, 4)}…${k.slice(-4)}`);
const todayKstYmd = (now = Date.now()) => new Date(now + KST).toISOString().slice(0, 10).replace(/-/g, '');
const yesterdayKstYmd = (now = Date.now()) => new Date(now + KST - 86400_000).toISOString().slice(0, 10).replace(/-/g, '');

interface StoredConfig extends NewsAlertConfig {
  geminiEnc?: string;
  geminiHint?: string;
}

function popupHtml(ev: NewsAlertItem): string {
  const color = ev.analysis.sentiment === 'positive' ? '#f06161' : ev.analysis.sentiment === 'negative' ? '#4a9eff' : '#9aa0aa';
  const bg = ev.analysis.sentiment === 'positive' ? '#2c1719' : ev.analysis.sentiment === 'negative' ? '#142030' : '#1b1d24';
  const badge = sentimentLabel(ev.analysis.sentiment);
  const kind = ev.item.isDisclosure ? '공시' : '뉴스';
  const px = ev.flow?.price ? `${Math.round(ev.flow.price).toLocaleString('ko-KR')}원` : '';
  const chg =
    ev.flow?.changePct !== undefined && Number.isFinite(ev.flow.changePct)
      ? `${ev.flow.changePct >= 0 ? '+' : ''}${ev.flow.changePct.toFixed(2)}%`
      : '';
  const flow = ev.flow?.summary && ev.flow.summary !== '수급 데이터 없음' ? ev.flow.summary : '';
  return `<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>${esc(badge)} ${esc(ev.name)}</title><style>
*{box-sizing:border-box}html,body{margin:0;height:100%}
body{font:12px/1.45 "Malgun Gothic","Segoe UI",sans-serif;background:#15171c;color:#e0e3e8;border:1px solid ${color};overflow:hidden;display:flex;flex-direction:column}
header{display:flex;align-items:center;gap:6px;padding:6px 10px;background:${bg};-webkit-app-region:drag}
.tag{background:${color};color:#fff;font-weight:700;padding:1px 6px;border-radius:4px;font-size:11px}
header b{font-size:13px;color:#fff}header .meta{color:#b0b6c2;margin-left:auto;font-size:11px}
header a{-webkit-app-region:no-drag;color:#d7dae0;text-decoration:none;padding:0 6px;border:1px solid #555;border-radius:3px;font-size:11px}
header a:hover{background:#3a3f4a}
main{padding:8px 10px;flex:1;overflow:hidden;display:flex;flex-direction:column;gap:5px}
.tit{font-weight:700;color:#fff;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}
.sum{color:#c7ccd6;font-size:11.5px;display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;overflow:hidden}
.flow{margin-top:auto;color:#9ed0ff;font-size:11px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;border-top:1px solid #2b303a;padding-top:4px}
</style></head><body>
<header>
  <span class="tag">${esc(badge)}·${esc(kind)}</span>
  <b>${esc(ev.name)}</b>
  <span class="meta">${esc(px)} ${esc(chg)}</span>
  <a href="https://news.invalid/open/${encodeURIComponent(ev.code)}/${encodeURIComponent(ev.id)}">열기</a>
  <a href="https://news.invalid/close">닫기</a>
</header>
<main>
  <div class="tit">${esc(ev.item.title)}</div>
  <div class="sum">${esc(ev.analysis.summary)}</div>
  ${flow ? `<div class="flow">수급 · ${esc(flow)}</div>` : ''}
</main>
</body></html>`;
}

class NewsAlertPopups {
  private open = new Map<string, BrowserWindow>();

  constructor(
    private onOpen: (code: string, id: string) => void,
    private onSeen: (id: string) => void,
  ) {}

  show(ev: NewsAlertItem, cfg: NewsAlertConfig): void {
    if (!cfg.popup) return;
    if (cfg.sound) shell.beep();
    if (this.open.size >= POPUP_MAX_OPEN) {
      const oldest = this.open.keys().next().value;
      if (oldest) this.open.get(oldest)?.destroy();
    }
    const win = new BrowserWindow({
      width: POPUP_W,
      height: POPUP_H,
      frame: false,
      resizable: false,
      skipTaskbar: true,
      alwaysOnTop: true,
      focusable: false,
      show: false,
      backgroundColor: '#15171c',
      webPreferences: { sandbox: true, contextIsolation: true, nodeIntegration: false, javascript: false },
    });
    const id = ev.id;
    this.open.set(id, win);
    this.layout();
    win.webContents.on('will-navigate', (e, url) => {
      e.preventDefault();
      if (url.startsWith('https://news.invalid/open/')) {
        const parts = url.slice('https://news.invalid/open/'.length).split('/');
        this.onSeen(id);
        this.onOpen(decodeURIComponent(parts[0] || ev.code), decodeURIComponent(parts[1] || id));
        win.destroy();
      } else if (url === 'https://news.invalid/close') {
        this.onSeen(id);
        win.destroy();
      }
    });
    win.webContents.setWindowOpenHandler(() => ({ action: 'deny' }));
    let timer: NodeJS.Timeout | null = null;
    if (cfg.autoCloseSec > 0) {
      timer = setTimeout(() => !win.isDestroyed() && win.destroy(), cfg.autoCloseSec * 1000);
    }
    win.on('closed', () => {
      if (timer) clearTimeout(timer);
      this.open.delete(id);
      this.layout();
    });
    void win.loadURL(`data:text/html;charset=utf-8,${encodeURIComponent(popupHtml(ev))}`).then(() => {
      if (!win.isDestroyed()) win.showInactive();
    });
  }

  private layout(): void {
    const { workArea } = screen.getPrimaryDisplay();
    let idx = 0;
    for (const w of this.open.values()) {
      if (w.isDestroyed()) continue;
      const x = workArea.x + workArea.width - POPUP_W - POPUP_MARGIN;
      const y = workArea.y + workArea.height - POPUP_MARGIN - (idx + 1) * POPUP_H - idx * POPUP_GAP;
      w.setBounds({ x, y: Math.max(workArea.y + POPUP_MARGIN, y), width: POPUP_W, height: POPUP_H });
      idx++;
    }
  }

  closeAll(): void {
    for (const w of [...this.open.values()]) if (!w.isDestroyed()) w.destroy();
    this.open.clear();
  }
}

interface WatcherDeps {
  backend: () => MarketBackend | null;
  master: { get(code: string): MasterItem | undefined };
  kakao: KakaoTalk;
  holdings: () => string[];
  log: (line: string) => void;
  onStatus: (s: NewsWatcherStatus) => void;
  onAlert: (ev: NewsAlertItem) => void;
  onOpen: (code: string, id: string) => void;
}

export class NewsWatcher {
  private cfg: NewsAlertConfig = { ...NEWS_ALERT_DEFAULTS };
  private geminiEnc = '';
  private geminiHint = '';
  private items: NewsAlertItem[] = [];
  private seenIds = new Set<string>();
  private seededCodes = new Set<string>();
  private feedCache = new Map<string, NewsItem[]>();
  private timer: NodeJS.Timeout | null = null;
  private busy = false;
  private stopped = true;
  private lastPass?: number;
  private sessionAlerts = 0;
  private note?: string;
  private popups: NewsAlertPopups;

  constructor(private d: WatcherDeps) {
    this.loadConfig();
    this.loadHistory();
    this.popups = new NewsAlertPopups(
      (code, id) => d.onOpen(code, id),
      (id) => this.markRead([id]),
    );
  }

  private isKnown = (code: string) => !!this.d.master.get(code);

  private loadConfig(): void {
    try {
      if (!existsSync(cfgPath())) return;
      const raw = JSON.parse(readFileSync(cfgPath(), 'utf8')) as StoredConfig;
      this.cfg = mergeNewsAlertConfig(raw);
      this.geminiEnc = typeof raw.geminiEnc === 'string' ? raw.geminiEnc : '';
      this.geminiHint = typeof raw.geminiHint === 'string' ? raw.geminiHint : '';
    } catch (e) {
      this.d.log(`[news] 설정 읽기 실패: ${(e as Error).message}`);
    }
  }

  private writeConfig(): void {
    try {
      mkdirSync(newsDir(), { recursive: true });
      const out: StoredConfig = {
        ...this.cfg,
        ...(this.geminiEnc ? { geminiEnc: this.geminiEnc, geminiHint: this.geminiHint } : {}),
      };
      writeFileSync(cfgPath(), JSON.stringify(out, null, 2), 'utf8');
    } catch (e) {
      this.d.log(`[news] 설정 저장 실패: ${(e as Error).message}`);
    }
  }

  private loadHistory(): void {
    try {
      if (!existsSync(histPath())) return;
      const arr = JSON.parse(readFileSync(histPath(), 'utf8')) as NewsAlertItem[];
      if (!Array.isArray(arr)) return;
      const cut = Date.now() - HISTORY_MAX_AGE_MS;
      this.items = arr.filter((x) => x && x.id && x.at >= cut).slice(0, HISTORY_MAX);
      for (const it of this.items) if (it.item?.id) this.seenIds.add(it.item.id);
    } catch {
      this.items = [];
    }
  }

  private writeHistory(): void {
    try {
      mkdirSync(newsDir(), { recursive: true });
      writeFileSync(histPath(), JSON.stringify(this.items.slice(0, HISTORY_MAX)), 'utf8');
    } catch (e) {
      this.d.log(`[news] 알림 기록 저장 실패: ${(e as Error).message}`);
    }
  }

  getGeminiKey(): string {
    if (!this.geminiEnc || !safeStorage.isEncryptionAvailable()) return '';
    try {
      return safeStorage.decryptString(Buffer.from(this.geminiEnc, 'base64'));
    } catch {
      return '';
    }
  }

  saveGeminiKey(rawKey: string): NewsWatcherStatus {
    const key = String(rawKey || '').trim();
    if (!key) {
      this.geminiEnc = '';
      this.geminiHint = '';
    } else {
      if (!safeStorage.isEncryptionAvailable()) {
        throw new Error('OS 암호화(safeStorage)를 사용할 수 없어 Gemini API 키를 저장하지 않았습니다.');
      }
      this.geminiEnc = safeStorage.encryptString(key).toString('base64');
      this.geminiHint = maskKey(key);
    }
    this.writeConfig();
    const st = this.getStatus();
    this.d.onStatus(st);
    return st;
  }

  getConfig(): NewsAlertConfig {
    return { ...this.cfg };
  }

  saveConfig(raw: unknown): NewsAlertConfig {
    this.cfg = mergeNewsAlertConfig(raw);
    this.writeConfig();
    this.restartTimer();
    this.d.onStatus(this.getStatus());
    return this.getConfig();
  }

  setEnabled(on: boolean): NewsWatcherStatus {
    this.cfg = { ...this.cfg, enabled: !!on };
    this.writeConfig();
    this.restartTimer();
    const st = this.getStatus();
    this.d.onStatus(st);
    return st;
  }

  getStatus(): NewsWatcherStatus {
    const codes = this.targetCodes().length;
    return {
      enabled: this.cfg.enabled,
      state: !this.cfg.enabled ? 'off' : this.d.backend() ? 'run' : 'idle',
      tab: this.cfg.tab,
      codes,
      lastPass: this.lastPass,
      alerts: this.sessionAlerts,
      unread: this.items.filter((x) => !x.read).length,
      hasGeminiKey: !!this.geminiEnc,
      geminiKeyHint: this.geminiHint || undefined,
      note: this.note,
    };
  }

  getHistory(): NewsAlertItem[] {
    return [...this.items];
  }

  markRead(ids: string[] | null): NewsAlertItem[] {
    const set = ids ? new Set(ids) : null;
    let changed = false;
    for (const it of this.items) {
      if ((!set || set.has(it.id)) && !it.read) {
        it.read = true;
        changed = true;
      }
    }
    if (changed) {
      this.writeHistory();
      this.d.onStatus(this.getStatus());
    }
    return this.getHistory();
  }

  removeHistory(ids: string[] | null): NewsAlertItem[] {
    if (!ids) this.items = [];
    else {
      const set = new Set(ids);
      this.items = this.items.filter((x) => !set.has(x.id));
    }
    this.writeHistory();
    this.d.onStatus(this.getStatus());
    return this.getHistory();
  }

  private targetCodes(): string[] {
    const out = new Set<string>();
    const fromTab = tabCodes(loadWatchFile()?.groups || [], this.cfg.tab) || [];
    for (const c of fromTab) out.add(c);
    if (this.cfg.includeHoldings) {
      for (const c of this.d.holdings()) if (/^[0-9A-Z]{6}$/.test(c)) out.add(c);
    }
    return [...out].slice(0, WATCH_MAX_CODES);
  }

  /** webOnly: without the KIS news call (stock info window) */
  async getFeed(code: string, webOnly = false): Promise<NewsFeedResult> {
    const be = webOnly ? null : this.d.backend();
    const res = await fetchStockNewsFeed(code, () => (be ? be.news(code) : Promise.resolve([])), this.isKnown);
    if (!webOnly) this.feedCache.set(code, res.items);
    return res;
  }

  async getFlow(code: string): Promise<NewsFlowSummary> {
    const be = this.d.backend();
    if (!be) return { summary: '수급 데이터 없음 (로그인 필요)' };
    const [qRes, iRes, dRes] = await Promise.allSettled([
      be.quote(code),
      be.investorIntraday(code),
      be.investor(code),
    ]);
    return summarizeFlow(
      qRes.status === 'fulfilled' ? qRes.value : null,
      iRes.status === 'fulfilled' ? iRes.value : null,
      dRes.status === 'fulfilled' ? dRes.value : null,
    );
  }

  async getDetail(item: NewsItem, forceGemini = false): Promise<NewsDetailResult> {
    const peers = this.feedCache.get(item.code) || [];
    const [bodyRes, flow] = await Promise.all([
      fetchNewsBody(item, peers, this.isKnown),
      this.getFlow(item.code),
    ]);
    const fullItem: NewsItem = {
      ...item,
      body: bodyRes.body || item.body,
      url: bodyRes.url || item.url || naverNewsSearchUrl(item.title),
      codes: bodyRes.codes.length ? bodyRes.codes : item.codes,
    };
    let analysis: NewsAnalysis = analyzeNewsRule(fullItem);
    const shouldGemini = forceGemini || this.cfg.useGemini;
    if (shouldGemini) {
      const apiKey = this.getGeminiKey();
      if (apiKey) {
        const name = this.d.master.get(fullItem.code)?.name || fullItem.code;
        const ai = await analyzeNewsWithGemini(apiKey, this.cfg.geminiModel, name, fullItem, flow);
        if (ai) analysis = ai;
      }
    }
    fullItem.analysis = analysis;
    return { item: fullItem, analysis, flow };
  }

  start(): void {
    if (!this.stopped) return;
    this.stopped = false;
    this.restartTimer();
    this.d.onStatus(this.getStatus());
  }

  private restartTimer(): void {
    if (this.timer) clearInterval(this.timer);
    this.timer = null;
    if (this.stopped || !this.cfg.enabled) return;
    const ms = Math.max(30, this.cfg.pollSec) * 1000;
    this.timer = setInterval(() => void this.tick(), ms);
    setTimeout(() => !this.stopped && this.cfg.enabled && void this.tick(), 3000);
  }

  stop(): void {
    this.stopped = true;
    if (this.timer) clearInterval(this.timer);
    this.timer = null;
  }

  closeAll(): void {
    this.popups.closeAll();
  }

  async tick(): Promise<void> {
    if (this.busy || !this.cfg.enabled) return;
    const be = this.d.backend();
    if (!be) return;
    const codes = this.targetCodes();
    if (!codes.length) {
      this.note = `감시 대상 종목이 없습니다 (탭 "${this.cfg.tab}")`;
      this.d.onStatus(this.getStatus());
      return;
    }
    this.busy = true;
    this.note = undefined;
    try {
      const today = todayKstYmd();
      const yest = yesterdayKstYmd();
      for (const code of codes) {
        if (this.stopped || !this.cfg.enabled || this.d.backend() !== be) break;
        try {
          const feed = await this.getFeed(code);
          if (!this.seededCodes.has(code)) {
            for (const it of feed.items) this.seenIds.add(it.id);
            this.seededCodes.add(code);
            continue;
          }
          const fresh = feed.items.filter((it) => !this.seenIds.has(it.id));
          for (const it of fresh) this.seenIds.add(it.id);
          // Only alert on today/yesterday items (avoid ancient backfill appearing as fresh)
          const recent = fresh.filter((it) => it.date === today || it.date === yest).slice(0, 3);
          for (const it of recent) {
            const detail = await this.getDetail(it, false);
            if (this.cfg.onlyDirectional && detail.analysis.sentiment === 'neutral') continue;
            await this.emitAlert(detail.item, detail.analysis, detail.flow);
          }
        } catch (e) {
          this.note = `${code}: ${(e as Error).message}`;
        }
        await new Promise((r) => setTimeout(r, 250));
      }
      this.lastPass = Date.now();
    } finally {
      this.busy = false;
      this.d.onStatus(this.getStatus());
    }
  }

  private async emitAlert(item: NewsItem, analysis: NewsAnalysis, flow?: NewsFlowSummary): Promise<void> {
    const name = this.d.master.get(item.code)?.name || item.code;
    const ev: NewsAlertItem = {
      id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
      at: Date.now(),
      code: item.code,
      name,
      item,
      analysis,
      flow,
      read: false,
    };
    this.items.unshift(ev);
    if (this.items.length > HISTORY_MAX) this.items = this.items.slice(0, HISTORY_MAX);
    this.sessionAlerts++;
    this.writeHistory();
    this.popups.show(ev, this.cfg);
    this.d.onAlert(ev);
    this.d.onStatus(this.getStatus());
    if (this.cfg.kakao) {
      const link = item.url || `https://m.stock.naver.com/domestic/stock/${item.code}/total`;
      this.d.kakao.send(formatNewsAlertText(ev, 200), link).then(
        () => {
          ev.kakao = 'sent';
          this.writeHistory();
        },
        (e) => {
          ev.kakao = 'failed';
          ev.kakaoError = (e as Error).message;
          this.writeHistory();
        },
      );
    }
  }

  async testAlert(): Promise<NewsAlertItem> {
    const item: NewsItem = {
      id: `test:${Date.now()}`,
      code: '005930',
      date: todayKstYmd(),
      time: '101500',
      title: '[테스트] 삼성전자, 대규모 공급계약 체결 공시',
      source: '알림 테스트',
      sourceKind: 'kind',
      isDisclosure: true,
      url: 'https://m.stock.naver.com/domestic/stock/005930/total',
      codes: ['005930', '000660'],
      body: '테스트 알림입니다. 실제 기사나 공시가 발생하면 본문 요약, 호재·악재 판정 및 수급 동향을 함께 표시합니다.',
    };
    const analysis = analyzeNewsRule(item);
    const flow: NewsFlowSummary = {
      price: 68500,
      changePct: 2.39,
      intradayForeign: 124500,
      intradayInst: 38200,
      recentDays: 5,
      recentForeign: 420000,
      recentInst: 185000,
      summary: '장중 추정 외인 +124,500주 · 기관 +38,200주 | 최근 5일 외인·기관 동반 순매수',
    };
    const ev: NewsAlertItem = {
      id: `test-${Date.now()}`,
      at: Date.now(),
      code: item.code,
      name: this.d.master.get('005930')?.name || '삼성전자',
      item,
      analysis,
      flow,
      read: true,
    };
    this.popups.show(ev, { ...this.cfg, popup: true });
    return ev;
  }
}
