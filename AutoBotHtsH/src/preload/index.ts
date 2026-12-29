// Update log
// - [2026-11-06] type=feat (HtsH bridge: window.hts (auth, market inquiry calls, master search, realtime subscribe + data/status events),
//   window.winCtl (title-bar window buttons), window.appAbout (shared About dialog), window.updater (shared update dialog). The app secret
//   goes to main once at login and never comes back)
// - [2026-11-19] type=feat (watchLoad / watchSave / watchPicks / watchDir / watchOpenDir - watchlist file and picks files)
// - [2026-11-20] type=feat (AutoBotHtsH: window.api = the AutoBotH bridge (src/bot/preload) for the bot windows)
// - [2026-11-20] type=feat (hts.setZoom: page zoom factor for the 글자 크기 setting (webFrame, this window only))
// - [2026-11-21] type=feat (rebound*: status / on-off / test popup / folder of the rebound watcher, onReboundOpen (a popup's "열기"))
// - [2026-11-22] type=feat (reboundHistory* (alert history, unread count), reboundKakao* (KakaoTalk app keys, login, test message))

import { api as botApi } from '../bot/preload/index';
import { contextBridge, ipcRenderer, webFrame } from 'electron';
import type { MasterItem, KisEnv } from '../shared/kis';
import type { Res } from '../shared/market';
import type { Balance, Buyable, Fill, OpenOrder, OrderReq, OrderResult, OrderState, OrderType, ReviseReq } from '../shared/order';
import type { KisClientStats } from '../main/kisClient';
import type { KisWsStats } from '../main/realtime';
import type { PickGroup, PicksEntry } from '../shared/watchPicks';
import type { VwapTrailResponse } from '../shared/vwapTrail';
import type { ReboundConfig } from '../shared/rebound';
import type { HistoryItem } from '../main/reboundHistory';
import type { KakaoState as KakaoStateT } from '../main/reboundKakao';
import type { BotAlertConfig, BotAlertEvent } from '../bot/shared/botAlerts';
import type { PriceAlertDir, PriceAlertRule } from '../shared/priceAlerts';
import type { ProfileAi, StockProfile, ThemeRef } from '../shared/stockProfile';
import type { NewsAlertConfig, NewsAlertItem, NewsDetailResult, NewsFeedResult, NewsFlowSummary, NewsItem, NewsWatcherStatus } from '../shared/news';

export type ReboundHistoryItem = HistoryItem;
export type KakaoState = KakaoStateT;
type KakaoRes = { ok: boolean; state: KakaoState; error?: string };

type WatchFile = { groups: PickGroup[]; imported: Record<string, number | string> };

export interface ReboundStatus {
  enabled: boolean;
  tab: string;
  state: 'off' | 'rest' | 'login' | 'notab' | 'run';
  codes: number;
  lastPass?: number;
  passMs?: number;
  judged?: number;
  failed?: number;
  alerts: number;
  note?: string;
}

const on = <T>(ch: string, cb: (d: T) => void) => {
  const h = (_e: unknown, d: T) => cb(d);
  ipcRenderer.on(ch, h);
  return () => ipcRenderer.removeListener(ch, h);
};

export interface KisTelemetry {
  mode: 'kis' | 'demo' | 'guest' | null;
  env: KisEnv;
  rest: KisClientStats | null;
  ws: KisWsStats | null;
}

export interface CancelAllResult {
  total: number;
  cancelled: number;
  remaining: number;
  failed: string[];
}

export interface AuthState {
  status: 'in' | 'out';
  mode: 'kis' | 'demo' | 'guest' | null;
  env: KisEnv;
  keyHint: string;
  remember: boolean;
  hasSaved: boolean;
  tokenExpiresAt?: number;
  master: { size: number; date: string; error: string };
  rt: { status: 'off' | 'connecting' | 'on' | 'error'; msg?: string };
  specCommit: string;
  /** [2026-11-23] guest mode: the host connected to (or the saved one) */
  guest?: { url: string; hasSaved: boolean };
}

/** [2026-11-23] this PC as the guests' host (main/guest.ts) */
export interface GuestHostState {
  enabled: boolean;
  port: number;
  hasPassword: boolean;
  passMin: number;
  addresses: string[];
  on: boolean;
  clients: number;
  calls: number;
  error: string;
}

const hts = {
  /** [2026-11-20] 글자 크기: zoom factor 0.7 - 1.6 */
  setZoom: (f: number) => webFrame.setZoomFactor(Math.min(1.6, Math.max(0.7, Number(f) || 1))),
  version: ipcRenderer.sendSync('get-app-version') as string,
  authState: (): Promise<AuthState> => ipcRenderer.invoke('auth:state'),
  login: (req: { env: KisEnv; appKey?: string; appSecret?: string; remember: boolean; useSaved?: boolean }): Promise<Res<AuthState>> => ipcRenderer.invoke('auth:login', req),
  demo: (): Promise<AuthState> => ipcRenderer.invoke('auth:demo'),
  /** [2026-11-23] guest mode: connect to a host / forget the saved host; the host's relay setting */
  guestLogin: (req: { url?: string; password?: string; remember?: boolean; useSaved?: boolean }): Promise<Res<AuthState>> => ipcRenderer.invoke('auth:guest', req),
  guestForget: (): Promise<AuthState> => ipcRenderer.invoke('auth:guestForget'),
  guestHostState: (): Promise<GuestHostState> => ipcRenderer.invoke('guest:hostState'),
  guestHostSave: (req: { enabled: boolean; port: number; password?: string }): Promise<Res<GuestHostState>> => ipcRenderer.invoke('guest:hostSave', req),
  logout: (forget: boolean): Promise<AuthState> => ipcRenderer.invoke('auth:logout', forget),
  onAuth: (cb: (s: AuthState) => void) => on('auth:state', cb),
  kisTelemetry: (): Promise<KisTelemetry> => ipcRenderer.invoke('kis:telemetry'),
  call: <T>(method: string, ...args: unknown[]): Promise<Res<T>> => ipcRenderer.invoke('mkt:call', method, ...args),
  search: (q: string): Promise<MasterItem[]> => ipcRenderer.invoke('master:search', q),
  symbol: (code: string): Promise<MasterItem | null> => ipcRenderer.invoke('master:get', code),
  refreshMaster: () => ipcRenderer.invoke('master:refresh'),
  sub: (tr: string, code: string) => ipcRenderer.send('rt:sub', tr, code),
  unsub: (tr: string, code: string) => ipcRenderer.send('rt:unsub', tr, code),
  onRt: (cb: (d: { tr: string; code: string; rec: Record<string, string> }[]) => void) => on('rt:data', cb),
  onRtStatus: (cb: (s: AuthState['rt']) => void) => on('rt:status', cb),
  log: (): Promise<string[]> => ipcRenderer.invoke('app:log'),
  // [2026-11-19] watchlist file + picks files (%APPDATA%\htsh\watchlist)
  watchLoad: (): Promise<WatchFile | null> => ipcRenderer.invoke('watch:load'),
  watchSave: (w: WatchFile): Promise<boolean> => ipcRenderer.invoke('watch:save', w),
  watchPicks: (): Promise<PicksEntry[]> => ipcRenderer.invoke('watch:picks'),
  watchDir: (): Promise<string> => ipcRenderer.invoke('watch:dir'),
  watchOpenDir: (): Promise<string> => ipcRenderer.invoke('watch:openDir'),
  // [2026-11-21] rebound watcher (watchlist tab "TEST": detection + popup only)
  reboundStatus: (): Promise<ReboundStatus> => ipcRenderer.invoke('rebound:status'),
  reboundEnable: (on: boolean): Promise<ReboundStatus> => ipcRenderer.invoke('rebound:enable', on),
  reboundTest: (): Promise<void> => ipcRenderer.invoke('rebound:test'),
  // [2026-11-21] settings dialog: the whole config (the main process makes it safe and writes config.json); refresh = read the tab again
  reboundConfig: (): Promise<ReboundConfig> => ipcRenderer.invoke('rebound:config'),
  reboundSaveConfig: (cfg: ReboundConfig): Promise<{ config: ReboundConfig; status: ReboundStatus }> => ipcRenderer.invoke('rebound:saveConfig', cfg),
  reboundRefresh: (): Promise<void> => ipcRenderer.invoke('rebound:refresh'),
  // [2026-11-22] alert history (ids = null: all) and the number of unread alerts
  reboundVwapTrail: (day: string, code: string): Promise<VwapTrailResponse> => ipcRenderer.invoke('rebound:vwapTrail', day, code),
  reboundHistory: (): Promise<ReboundHistoryItem[]> => ipcRenderer.invoke('rebound:history'),
  reboundUnread: (): Promise<number> => ipcRenderer.invoke('rebound:unread'),
  reboundHistoryRead: (ids: string[] | null): Promise<void> => ipcRenderer.invoke('rebound:historyRead', ids),
  reboundHistoryRemove: (ids: string[] | null): Promise<void> => ipcRenderer.invoke('rebound:historyRemove', ids),
  reboundHistoryPopup: (id: string): Promise<void> => ipcRenderer.invoke('rebound:historyPopup', id),
  onReboundUnread: (cb: (n: number) => void) => on('rebound:unread', cb),
  // [2026-11-22] KakaoTalk "나에게 보내기": the key / secret go to main once and never come back
  reboundKakaoState: (): Promise<KakaoState> => ipcRenderer.invoke('rebound:kakaoState'),
  reboundKakaoSave: (a: { restKey?: string; clientSecret?: string; redirectUri?: string }): Promise<KakaoRes> => ipcRenderer.invoke('rebound:kakaoSave', a),
  reboundKakaoLogin: (): Promise<KakaoRes> => ipcRenderer.invoke('rebound:kakaoLogin'),
  reboundKakaoLogout: (): Promise<KakaoRes> => ipcRenderer.invoke('rebound:kakaoLogout'),
  reboundKakaoTest: (): Promise<KakaoRes> => ipcRenderer.invoke('rebound:kakaoTest'),
  reboundKakaoBotFiles: (): Promise<KakaoRes> => ipcRenderer.invoke('rebound:kakaoBotFiles'),
  reboundOpenDir: (): Promise<string> => ipcRenderer.invoke('rebound:openDir'),
  onReboundStatus: (cb: (s: ReboundStatus) => void) => on('rebound:status', cb),
  onReboundOpen: (cb: (a: { code: string; id: string }) => void) => on('rebound:open', cb),
  // [2026-11-26] order window: the main process confirms every order in a native dialog; the account number comes back masked
  orderState: (): Promise<OrderState> => ipcRenderer.invoke('ord:state'),
  /** [2026-12-01] the exchange a new order of the symbol goes to now (KRX / NXT pre / after-market) */
  orderVenue: (code: string): Promise<Res<{ venue: 'KRX' | 'NXT'; label: string }>> => ipcRenderer.invoke('ord:venue', code),
  orderSetAccount: (text: string | null): Promise<Res<OrderState>> => ipcRenderer.invoke('ord:setAccount', text),
  orderBuyable: (code: string, type: OrderType, price: number): Promise<Res<Buyable>> => ipcRenderer.invoke('ord:buyable', code, type, price),
  orderBalance: (): Promise<Res<Balance>> => ipcRenderer.invoke('ord:balance'),
  orderOpen: (): Promise<Res<OpenOrder[]>> => ipcRenderer.invoke('ord:open'),
  /** the account's filled orders of today, or of a past day (YYYYMMDD, the last 90 days) */
  orderFills: (ymd?: string): Promise<Res<Fill[]>> => ipcRenderer.invoke('ord:fills', ymd),
  orderPlace: (o: OrderReq): Promise<Res<OrderResult>> => ipcRenderer.invoke('ord:place', o),
  orderRevise: (r: ReviseReq & { code: string; side: string }): Promise<Res<OrderResult>> => ipcRenderer.invoke('ord:revise', r),
  orderCancelAll: (): Promise<Res<CancelAllResult>> => ipcRenderer.invoke('ord:cancelAll'),
  // [2026-12-12] #3 opt-in bot/order alert notifications (popup + KakaoTalk)
  botAlertConfig: (): Promise<BotAlertConfig> => ipcRenderer.invoke('botAlert:config'),
  botAlertSave: (cfg: BotAlertConfig): Promise<BotAlertConfig> => ipcRenderer.invoke('botAlert:save', cfg),
  botAlertHistory: (): Promise<BotAlertEvent[]> => ipcRenderer.invoke('botAlert:history'),
  botAlertHistoryClear: (): Promise<BotAlertEvent[]> => ipcRenderer.invoke('botAlert:historyClear'),
  botAlertTest: (): Promise<{ ok: boolean; error?: string }> => ipcRenderer.invoke('botAlert:test'),
  botAlertLossCfg: (enabled: boolean, limitKrw: number): void => ipcRenderer.send('botAlert:lossCfg', enabled, limitKrw),
  botAlertNotify: (ev: BotAlertEvent): Promise<void> => ipcRenderer.invoke('botAlert:notify', ev),
  // [2026-12-12] #7 target price alerts (notification only, no auto-order)
  priceAlertList: (): Promise<PriceAlertRule[]> => ipcRenderer.invoke('priceAlert:list'),
  priceAlertAdd: (req: { code: string; name: string; dir: PriceAlertDir; target: number }): Promise<PriceAlertRule[]> => ipcRenderer.invoke('priceAlert:add', req),
  priceAlertRemove: (id: string): Promise<PriceAlertRule[]> => ipcRenderer.invoke('priceAlert:remove', id),
  priceAlertToggle: (id: string, enabled: boolean): Promise<PriceAlertRule[]> => ipcRenderer.invoke('priceAlert:toggle', id, enabled),
  onPriceAlertUpdated: (cb: (rules: PriceAlertRule[]) => void) => on('priceAlert:updated', cb),
  // [2026-12-29] stock info window: company profile from public pages
  stockProfile: (code: string, force?: boolean): Promise<Res<StockProfile>> => ipcRenderer.invoke('profile:get', code, !!force),
  stockThemes: (code: string): Promise<Res<ThemeRef[]>> => ipcRenderer.invoke('profile:themes', code),
  stockProfileAi: (facts: string): Promise<Res<ProfileAi>> => ipcRenderer.invoke('profile:ai', facts),
  // [2026-12-24] multi-source stock news/disclosure viewer, analyzer & alert watcher
  newsFeed: (code: string, webOnly?: boolean): Promise<NewsFeedResult> => ipcRenderer.invoke('news:feed', code, !!webOnly),
  newsDetail: (item: NewsItem, forceGemini?: boolean): Promise<NewsDetailResult> => ipcRenderer.invoke('news:detail', item, !!forceGemini),
  newsFlow: (code: string): Promise<NewsFlowSummary> => ipcRenderer.invoke('news:flow', code),
  newsConfig: (): Promise<NewsAlertConfig> => ipcRenderer.invoke('news:config'),
  newsSaveConfig: (cfg: NewsAlertConfig): Promise<{ config: NewsAlertConfig; status: NewsWatcherStatus }> => ipcRenderer.invoke('news:saveConfig', cfg),
  newsSaveGeminiKey: (key: string): Promise<{ ok: boolean; error?: string; status: NewsWatcherStatus }> => ipcRenderer.invoke('news:saveGeminiKey', key),
  newsStatus: (): Promise<NewsWatcherStatus> => ipcRenderer.invoke('news:status'),
  newsEnable: (on: boolean): Promise<NewsWatcherStatus> => ipcRenderer.invoke('news:enable', on),
  newsHistory: (): Promise<NewsAlertItem[]> => ipcRenderer.invoke('news:history'),
  newsHistoryRead: (ids: string[] | null): Promise<NewsAlertItem[]> => ipcRenderer.invoke('news:historyRead', ids),
  newsHistoryRemove: (ids: string[] | null): Promise<NewsAlertItem[]> => ipcRenderer.invoke('news:historyRemove', ids),
  newsTest: (): Promise<NewsAlertItem> => ipcRenderer.invoke('news:test'),
  openExternal: (url: string): Promise<void> => ipcRenderer.invoke('news:openExternal', url),
  onNewsStatus: (cb: (s: NewsWatcherStatus) => void) => on('news:status', cb),
  onNewsAlert: (cb: (ev: NewsAlertItem) => void) => on('news:alert', cb),
  onNewsOpen: (cb: (a: { code: string; id: string }) => void) => on('news:open', cb),
};

export type Hts = typeof hts;

contextBridge.exposeInMainWorld('hts', hts);
// [2026-11-20] AutoBotHtsH: the AutoBotH API (bot control, log sessions, price service) for the bot windows
contextBridge.exposeInMainWorld('api', botApi);

// [2026-11-27] alert / confirm through the main process (renderer main.tsx replaces window.alert / window.confirm with these)
contextBridge.exposeInMainWorld('nativeDialog', {
  alert: (text: string): void => void ipcRenderer.sendSync('dialog:native', 'alert', String(text ?? '')),
  confirm: (text: string): boolean => ipcRenderer.sendSync('dialog:native', 'confirm', String(text ?? '')) === true,
});

contextBridge.exposeInMainWorld('winCtl', {
  minimize: () => ipcRenderer.send('win-minimize'),
  toggleMaximize: () => ipcRenderer.send('win-toggle-maximize'),
  close: () => ipcRenderer.send('win-close'),
  isMaximized: (): Promise<boolean> => ipcRenderer.invoke('win-is-maximized'),
  onMaximized: (cb: (m: boolean) => void) => on('win-maximized-changed', cb),
});

contextBridge.exposeInMainWorld('appAbout', {
  info: () => ipcRenderer.invoke('app-about:info'),
  openWebsite: () => ipcRenderer.invoke('app-about:open-website'),
  contact: (msg: unknown) => ipcRenderer.invoke('app-about:contact', msg),
  copyEmail: () => ipcRenderer.invoke('app-about:copy-email'),
});

contextBridge.exposeInMainWorld('updater', {
  check: () => ipcRenderer.invoke('update-check'),
  download: () => ipcRenderer.invoke('update-download'),
  install: () => ipcRenderer.send('update-install'),
  cancel: () => ipcRenderer.send('update-cancel'),   // [2026-11-23] new update dialog
  onAvailable: (cb: (info: unknown) => void) => ipcRenderer.on('update-available', (_e, info) => cb(info)),
  onProgress: (cb: (p: unknown) => void) => ipcRenderer.on('update-progress', (_e, p) => cb(p)),
});
