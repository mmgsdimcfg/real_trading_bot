// Update log
// - [2026-12-29] type=feat owner=claude (user 2026-12-29: 종목정보 종합 화면) profile:get / profile:themes / profile:ai (stockProfile.ts)
// - [2026-12-18] type=feat owner=copilot (market method investorIntraday (stock code checked like investorDaily))
// - [2026-12-15] type=feat (user 2026-12-15: VWAP 매수 후 직접 익절) profitTick: every PROFIT_TICK_MS while the bot is live, today's
//   bot holdings of the alert's scope (VWAP by default) are priced with this app's own quote and a holding that reached a profitPcts
//   level over its buy price gives one profitReach alert per level (popup / KakaoTalk by the bot alert settings) - notification only.
//   Codex 82: KIS backend only, fresh snapshot of today, realtime prices reused, 6 REST quotes per 20 s in turn, keys kept for the day
// - [2026-12-08] type=feat (user 2026-12-08: 반등감시 매수 확률 구간별) an alert also keeps the Edge AI probability of its symbol
//   (edgeProbNow of the bot main, filled in after the history entry is added)
// - [2026-12-04] type=feat (rebound: a reference detection (모멘텀 전환, user 2026-12-04) goes to the history only - a popup without
//   sound when setups.momentum.popup, never KakaoTalk)
// - [2026-11-06] type=feat (HtsH main process: frameless window (TermH-style title bar in the renderer), login with a KIS app key / app
//   secret (real or paper server) or demo mode, the market backend (KisMarket / DemoMarket) behind one IPC dispatcher with a fixed list of
//   inquiry methods, stock master search, realtime trades / order book forwarded in 100 ms batches, shared updater + About dialog.
//   Inquiry-only by construction: no account number is asked for, the KIS client allows only quotation/ranking TRs, and there is no order
//   code anywhere in the app)
// - [2026-11-06] type=fix (Tick charts showed no NXT trades: the renderer always subscribes H0STCNT0 / H0STASP0 (KRX only). For NXT-tradable
//   symbols on the real server the main process now subscribes the combined KRX + NXT TRs H0UNCNT0 / H0UNASP0 instead (route decided once
//   per tr+code and reused by unsubscribe) and hands the records back under the KRX TR names, so every window gets NXT trades unchanged)
// - [2026-11-06] type=feat ('ticks' market method (tick chart back-fill), its code checked like the other per-symbol calls)
// - [2026-11-12] type=feat (The KIS backend gets the stock master's NXT flag (no API call) for watchlist prices and NXT routing)
// - [2026-11-19] type=feat (watch:* IPC - watchlist groups in %APPDATA%\htsh\watchlist\watchlist.json, picks files of that folder, open
//   the folder in Explorer; chart cache folder for the KIS backend (chartCache.ts))
// - [2026-11-20] type=feat (AutoBotHtsH: the HtsH main process plus the AutoBotH main process (src/bot/main/botMain.ts - SSH / local
//   r016 control, log sessions, price service, scheduler; IPC channels and window.api unchanged). One window: attachBotWindow() after it
//   is created, botQuit() when it closes. importOnce.ts runs first so AutoBotH / HtsH settings are copied before any store opens)
// - [2026-11-21] type=feat (Rebound watcher (reboundPoller.ts) started with the window: watches the watchlist tab "TEST" on 1-minute bars
//   through the logged-in KIS backend (not in demo mode) and shows always-on-top popups (reboundAlert.ts). rebound:* IPC - status,
//   on / off, test popup, open the config / log folder; a popup's "열기" sends rebound:open (the renderer shows the symbol).
//   Popups close with the main window so the app still quits)
// - [2026-11-21] type=feat (rebound:config / rebound:saveConfig / rebound:refresh for the settings dialog (☰ > 반등 감시 설정))
// - [2026-11-22] type=feat (Rebound alerts are kept (reboundHistory.ts): every popup has a history item, the number of unread ones
//   goes to the renderer (rebound:unread) - a popup closed by hand / opened is read, one that closed by itself is not.
//   rebound:history* IPC (list, mark read, delete, show the popup again). KakaoTalk (reboundKakao.ts): with alert.kakao on, the
//   summary of each alert is sent to the user's own KakaoTalk; rebound:kakao* IPC (state, app keys, login, logout, test message))

// - [2026-11-23] type=feat (Guest mode (user 2026-11-23, guest.ts): auth:guest logs this PC in through another AutoBotHtsH (RemoteMarket,
//   no realtime feed - the windows poll); guest:host* lets a KIS-logged-in PC relay its market calls to guests (GuestHost, off by
//   default, port + password). Both the renderer and the guests go through callMarket() - the fixed list of inquiry methods)
// - [2026-12-08] type=feat (Single instance (user 2026-12-08): a second start exits at once (app.exit before any window or service)
//   and the running app's main window is restored / focused instead. The lock is per app folder, so a screen test with its own
//   AUTOBOTHTSH_USERDATA still starts)
import './importOnce';
import { app, BrowserWindow, dialog, ipcMain, Menu, screen, shell } from 'electron';
import { createRequire } from 'node:module';
import { appendFileSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { KisClient, KisError } from './kisClient';
import { KisMarket } from './kisMarket';
import { DemoTrader, KisTrader, type Trader } from './kisOrder';
import { maskAccount, ORDER_TYPE_KO, ORDER_TYPES, orderNeedsPrice, orderProblem, orderText, orderVenue, fillsDay, parseAccount, reviseProblem, venueProblem, type OrderReq, type OrderState, type OrderType, type OrderVenue, type ReviseReq } from '../shared/order';
import { DemoMarket, DEMO_MASTER } from './demoMarket';
import { Master } from './master';
import { DemoFeed, KisFeed, type Feed, type RtData, type RtStatus } from './realtime';
import { ChartDiskCache } from './chartCache';
import { loadWatchFile, saveWatchFile, scanPicks, watchDir, type WatchFile } from './watchlist';
import { forgetCreds, guestHostCfg, loginDefaults, rememberCreds, rememberGuest, saveGuestHostCfg, savedCreds, savedGuest, tokenStore, maskKey, saveAccount, savedAccount, type Creds } from './settings';
import { GUEST_PASS_MIN, GUEST_PORT_DEFAULT, GuestHost, lanAddresses, normalizeHostUrl, RemoteMarket } from './guest';
import { INDEX_INV_MARKET, type MarketBackend, type Res } from '../shared/market';
import { isCode, toKrxRecord, WS_COMBINED, type KisEnv, type WsTr } from '../shared/kis';
import { KIS_SPEC_COMMIT } from '../shared/kisSpec.generated';
import { attachBotWindow, botQuit, edgeProbNow, setBotAlertHook } from '../bot/main/botMain';
import { BotNotifier } from './botNotify';
import { detectProfitAlerts, pickProfitPrice, profitCandidates, profitKey } from '../bot/shared/botAlerts';
import { kstSecondOfDay } from '../shared/time';
import { PriceAlertStore } from './priceAlertStore';
import type { PriceAlertDir } from '../shared/priceAlerts';
import { localCollectorPid } from './collectorGuard';
import { RT_YIELD_MSG } from '../shared/collectorLock';
import { ReboundWatcher, sampleAlert } from './reboundPoller';
import { AlertPopups, reboundDir, type AlertInfo } from './reboundAlert';
import { ReboundHistory } from './reboundHistory';
import { KakaoTalk, type KakaoState } from './reboundKakao';
import { alertSummary, isReference } from '../shared/rebound';
import { StockProfiles, summarizeProfile } from './stockProfile';
import { NewsWatcher } from './newsWatcher';
import type { NewsItem } from '../shared/news';

const TASKBAR_TITLE_PAD = '⠀'.repeat(40);
app.on('browser-window-created', (_e, w) => {
  w.setTitle(String(w.getTitle() || '').replace(/⠀+$/, '') + TASKBAR_TITLE_PAD);
  w.on('page-title-updated', (e, title) => {
    e.preventDefault();
    w.setTitle(String(title || '').replace(/⠀+$/, '') + TASKBAR_TITLE_PAD);
  });
});

let win: BrowserWindow | null = null;

// [2026-12-08] one AutoBotHtsH at a time: a second start hands over to the running one (second-instance) and exits
const singleLock = app.requestSingleInstanceLock();
if (!singleLock) app.exit(0);
app.on('second-instance', () => {
  const w = win && !win.isDestroyed() ? win : BrowserWindow.getAllWindows()[0];
  if (!w) return;
  if (w.isMinimized()) w.restore();
  w.show();
  w.focus();
});
let backend: MarketBackend | null = null;
let client: KisClient | null = null;
let feed: Feed | null = null;
let rtStatus: { status: RtStatus; msg?: string } = { status: 'off' };
/** [2026-11-23] server (real / paper) of the host this PC is a guest of */
let guestEnv: KisEnv | null = null;
const master = new Master(DEMO_MASTER);
const logLines: string[] = [];

const log = (line: string) => {
  logLines.push(`${new Date().toISOString().slice(11, 19)} ${line}`);
  if (logLines.length > 300) logLines.shift();
};
const send = (ch: string, data: unknown) => {
  if (win && !win.isDestroyed()) win.webContents.send(ch, data);
};
const errMsg = (e: unknown) => String((e as Error)?.message || e).split('\n')[0];

function authState() {
  const d = loginDefaults();
  return {
    status: backend ? 'in' : 'out',
    mode: backend?.kind || null,
    env: client?.env || guestEnv || d.env,
    keyHint: client ? maskKey(client.creds.appKey) : d.keyHint,
    remember: d.remember,
    hasSaved: d.hasSaved,
    tokenExpiresAt: client?.tokenExpiresAt(),
    master: { size: master.size, date: master.date, error: master.error },
    rt: rtStatus,
    specCommit: KIS_SPEC_COMMIT,
    guest: { url: backend instanceof RemoteMarket ? backend.base : savedGuest()?.url || '', hasSaved: !!savedGuest() },
  };
}

// ---- realtime batching ----
let rtBuf: RtData[] = [];
let rtTimer: NodeJS.Timeout | null = null;
const lastRtPriceAt = new Map<string, number>();
const lastRtPrice = new Map<string, number>(); // [2026-12-15] the price itself, reused by the profit alert while fresh
function checkPriceAlerts(prices: Record<string, number>): void {
  const hit = priceAlerts.evaluate(prices);
  if (!hit.length) return;
  for (const h of hit) botNotifier.showPriceAlert(h.rule, h.price);
  send('priceAlert:updated', priceAlerts.list());
}
function onRt(raw: RtData) {
  const d: RtData = { ...raw, ...toKrxRecord(raw.tr, raw.rec) };
  if (d.tr === 'H0STASP0') rtBuf = rtBuf.filter((x) => !(x.tr === 'H0STASP0' && x.code === d.code));
  if ((d.tr === 'H0STCNT0' || d.tr === 'H0UNCNT0') && d.rec?.STCK_PRPR) {
    const px = Number(String(d.rec.STCK_PRPR).replace(/,/g, ''));
    if (Number.isFinite(px) && px > 0) {
      lastRtPriceAt.set(d.code, Date.now());
      lastRtPrice.set(d.code, px);
      checkPriceAlerts({ [d.code]: px });
    }
  }
  rtBuf.push(d);
  if (!rtTimer)
    rtTimer = setTimeout(() => {
      rtTimer = null;
      const b = rtBuf;
      rtBuf = [];
      send('rt:data', b);
    }, 100);
}
// ---- [2026-11-26] bot first (user 2026-11-26): KIS allows one realtime session per app key. While the bot's tick collector runs
// on this PC the app does not open (and gives up) its own session - quotes fall back to polling - and reconnects when the
// collector has ended. Real server only: the paper server is another session.
let yieldTimer: NodeJS.Timeout | null = null;
function yieldCheck(): void {
  const f = feed;
  if (!(f instanceof KisFeed) || client?.env !== 'real') return;
  const pid = localCollectorPid();
  if (pid !== null && !f.isPaused) {
    log(`[rt] 틱 수집기(pid ${pid}) 실행 중 - 앱 실시간을 끄고 주기 조회로 표시`);
    f.pause(RT_YIELD_MSG);
  } else if (pid === null && f.isPaused) {
    log('[rt] 틱 수집기 종료 - 앱 실시간 다시 연결');
    f.resume();
  }
}
function startYieldWatch(): void {
  stopYieldWatch();
  yieldCheck(); // before the first subscription can open a socket
  yieldTimer = setInterval(yieldCheck, 10_000);
}
function stopYieldWatch(): void {
  if (yieldTimer) clearInterval(yieldTimer);
  yieldTimer = null;
}

function onRtStatus(status: RtStatus, msg?: string) {
  // the yield reason stays on screen for as long as the feed is paused (a plain 'off' would drop it)
  if (!msg && status === 'off' && feed instanceof KisFeed && feed.isPaused) msg = RT_YIELD_MSG;
  rtStatus = { status, msg };
  if (msg) log(`[rt] ${msg}`);
  send('rt:status', rtStatus);
}

function closeSession() {
  demoTrader = null;
  rtRoutes.clear();
  stopYieldWatch();
  feed?.close();
  feed = null;
  backend = null;
  client = null;
  guestEnv = null;
  rtStatus = { status: 'off' };
}

async function login(req: { env: KisEnv; appKey?: string; appSecret?: string; remember: boolean; useSaved?: boolean }) {
  closeSession();
  let creds: Creds | null;
  if (req.useSaved) {
    creds = savedCreds();
    if (!creds) throw new Error('저장된 앱키가 없습니다.');
    creds = { ...creds, env: req.env };
  } else {
    const appKey = String(req.appKey || '').trim();
    const appSecret = String(req.appSecret || '').trim();
    if (appKey.length < 16 || appSecret.length < 16) throw new Error('앱키와 앱시크릿을 입력하세요.');
    creds = { env: req.env, appKey, appSecret };
  }
  const c = new KisClient(creds, tokenStore, log);
  await c.accessToken(); // validates the key (or reuses the cached token)
  client = c;
  backend = new KisMarket(c, (code) => (master.nxtKnown ? !!master.get(code)?.nxt : undefined), chartDisk());
  rememberCreds(creds, req.remember);
  feed = new KisFeed(creds.env, () => c.approvalKey(), onRt, onRtStatus);
  startYieldWatch();
  log(`[auth] 로그인 (${creds.env === 'real' ? '실전' : '모의'} 서버)`);
  void master.ensure().then(() => send('auth:state', authState()));
  return authState();
}

/** market methods the renderer may call - every one of them is an inquiry */
const METHODS = ['quote', 'orderbook', 'trades', 'ticks', 'chart', 'daily', 'investor', 'investorDaily', 'investorIntraday', 'info', 'multi', 'rank', 'index', 'news', 'nqFutures', 'indexInvestor', 'indexProgram', 'indexProgramToday', 'indexSectors', 'indexBreadth', 'k200Futures', 'fxQuote', 'marketFunds', 'indexAmounts', 'expIndex', 'viList', 'sectorReturns'] as const;
type Method = (typeof METHODS)[number];

ipcMain.handle('auth:state', () => authState());
ipcMain.handle('kis:telemetry', () => ({
  mode: backend?.kind || null,
  env: client?.env || guestEnv || loginDefaults().env,
  rest: client ? client.stats() : null,
  ws: feed instanceof KisFeed ? feed.stats() : null,
}));
ipcMain.handle('auth:login', async (_e, req) => {
  try {
    return { ok: true, data: await login(req) };
  } catch (e) {
    closeSession();
    const k = e as KisError;
    const hint =
      k.code === 'EGW00133' ? ' - 토큰은 1분에 한 번만 발급됩니다. 잠시 후 다시 시도하세요.' : k.code === 'EGW00103' || k.code === 'EGW00105' ? ' - 앱키/앱시크릿 또는 실전·모의 구분을 확인하세요.' : '';
    return { ok: false, error: errMsg(e) + hint, code: k.code };
  }
});
ipcMain.handle('auth:demo', () => {
  closeSession();
  const d = new DemoMarket();
  backend = d;
  feed = new DemoFeed(d, onRt, onRtStatus);
  log('[auth] 데모 모드');
  return authState();
});
ipcMain.handle('auth:logout', (_e, forget: boolean) => {
  closeSession();
  if (forget) forgetCreds();
  return authState();
});

// ---- [2026-11-26] order window (user 2026-11-26): the only code that sends orders. It is not part of callMarket, so a guest of this
// PC can never reach it; every order / revise / cancel is confirmed in a native dialog here in the main process and written to
// %APPDATA%\autobothtsh\orders\orders_YYYYMMDD.log ----
let demoTrader: DemoTrader | null = null;
function trader(): Trader | null {
  if (backend?.kind === 'demo') {
    const b = backend;
    return (demoTrader ??= new DemoTrader(
      (code) => b.quote(code).then((q) => q.price),
      (code) => master.get(code)?.name || DEMO_MASTER.find((m) => m.code === code)?.name || code,
    ));
  }
  if (backend?.kind === 'kis' && client) {
    const a = savedAccount(client.env);
    return a ? new KisTrader(client, a) : null;
  }
  return null;
}
/** [2026-12-01] (user 2026-12-01) the exchange of a new order now (orderVenue): KST time, the symbol's NXT tradability (KIS
 *  search_stock_info via the market backend - NXT-halted = no -, else the stock master's flag) and the server (paper = KRX only) */
async function venueOf(code: string): Promise<{ venue: OrderVenue; label: string }> {
  const hm = new Date(Date.now() + 9 * 3600000).toISOString().slice(11, 16).replace(':', '');
  const env: KisEnv = client?.env || 'paper';
  let nxt: boolean | undefined;
  if (backend instanceof KisMarket) nxt = await backend.isNxt(code).catch(() => undefined);
  else if (master.nxtKnown) nxt = !!master.get(code)?.nxt;
  return orderVenue(hm, nxt, backend?.kind === 'kis' ? env : 'paper');
}
function orderState(): OrderState {
  const mode = backend?.kind || null;
  const env = client?.env || guestEnv || loginDefaults().env;
  if (mode === 'demo') return { ready: true, mode, env, account: '데모 계좌', reason: '' };
  if (mode === 'kis' && client) {
    const a = savedAccount(client.env);
    return { ready: !!a, mode, env, account: a ? maskAccount(a) : '', reason: a ? '' : '계좌번호를 입력하면 주문할 수 있습니다.' };
  }
  return { ready: false, mode, env, account: '', reason: mode === 'guest' ? '게스트 모드에서는 주문할 수 없습니다.' : 'KIS 로그인 후 주문할 수 있습니다.' };
}
function orderLog(line: string): void {
  log(`[order] ${line}`);
  try {
    const now = new Date(Date.now() + 9 * 3600000).toISOString();
    const dir = join(app.getPath('userData'), 'orders');
    mkdirSync(dir, { recursive: true });
    appendFileSync(join(dir, `orders_${now.slice(0, 10).replace(/-/g, '')}.log`), `${now.slice(0, 19).replace('T', ' ')} ${line}\n`, 'utf8');
  } catch {
    /* the log file is a convenience - an order is never blocked by it */
  }
}
/** native confirmation of one order; the demo account of a screen test may skip it (HTSH_ORDER_NOCONFIRM=1) */
async function confirmOrder(title: string, text: string): Promise<boolean> {
  if (backend?.kind === 'demo' && process.env.HTSH_ORDER_NOCONFIRM === '1') return true;
  if (!win || win.isDestroyed()) return false;
  const st = orderState();
  const where = st.mode === 'demo' ? '데모 계좌 (실제 주문 아님)' : `${st.env === 'real' ? '실전' : '모의'} 계좌 ${st.account}`;
  const r = await dialog.showMessageBox(win, {
    type: st.mode === 'kis' && st.env === 'real' ? 'warning' : 'question',
    title,
    message: text,
    detail: `${where}\n\n주문을 전송할까요?`,
    buttons: ['주문 전송', '취소'],
    defaultId: 1,
    cancelId: 1,
    noLink: true,
  });
  return r.response === 0;
}
const ordRes = async <T>(f: () => Promise<T>): Promise<Res<T>> => {
  try {
    return { ok: true, data: await f() };
  } catch (e) {
    return { ok: false, error: errMsg(e), code: (e as KisError).code };
  }
};
const noTrader = '주문할 수 없는 상태입니다 (로그인 / 계좌번호 확인).';
const nameOf = (code: string) => master.get(code)?.name || DEMO_MASTER.find((m) => m.code === code)?.name;

ipcMain.handle('ord:state', () => orderState());
// [2026-12-01] the exchange a new order of `code` would go to now (shown in the order window; ord:place decides again)
ipcMain.handle('ord:venue', (_e, code: string) => ordRes(async () => venueOf(String(code || ''))));
ipcMain.handle('ord:setAccount', (_e, text: string | null) =>
  ordRes(async () => {
    if (backend?.kind !== 'kis' || !client) throw new Error('KIS 로그인 후 계좌번호를 저장할 수 있습니다.');
    if (text === null) saveAccount(client.env, null);
    else {
      const a = parseAccount(String(text));
      if (!a) throw new Error('계좌번호는 숫자 10자리(종합계좌번호 8자리 + 상품코드 2자리)로 입력하세요. 예: 12345678-01');
      saveAccount(client.env, a);
      orderLog(`계좌 저장 ${maskAccount(a)} (${client.env === 'real' ? '실전' : '모의'})`);
    }
    return orderState();
  }),
);
const asOrderType = (t: unknown): OrderType => (ORDER_TYPES.includes(t as OrderType) ? (t as OrderType) : 'limit');

ipcMain.handle('ord:buyable', (_e, code: string, type: string, price: number) =>
  ordRes(async () => {
    const t = trader();
    if (!t) throw new Error(noTrader);
    if (!isCode(String(code))) throw new Error('종목 코드 형식 오류');
    return t.buyable(String(code), asOrderType(type), Math.max(0, Math.round(Number(price)) || 0));
  }),
);
ipcMain.handle('ord:balance', () =>
  ordRes(async () => {
    const t = trader();
    if (!t) throw new Error(noTrader);
    return t.balance();
  }),
);
ipcMain.handle('ord:open', () =>
  ordRes(async () => {
    const t = trader();
    if (!t) throw new Error(noTrader);
    return t.openOrders();
  }),
);
ipcMain.handle('ord:fills', (_e, ymd?: unknown) =>
  ordRes(async () => {
    const t = trader();
    if (!t) throw new Error(noTrader);
    if (ymd === undefined || ymd === null) return t.fills();
    // [2026-12-29] 통합 내역 of a past day: the TR answers the last 3 months
    const day = fillsDay(ymd);
    if (!day) throw new Error('계좌 체결은 최근 90일까지만 조회할 수 있습니다.');
    return t.fills(day);
  }),
);
ipcMain.handle('ord:place', (_e, raw: Partial<OrderReq>) =>
  ordRes(async () => {
    const t = trader();
    if (!t) throw new Error(noTrader);
    if (raw?.side !== 'buy' && raw?.side !== 'sell') throw new Error('매수 / 매도를 고르세요.');
    const o: OrderReq = { code: String(raw.code || ''), side: raw.side, type: asOrderType(raw.type), qty: Number(raw.qty), price: Number(raw.price) || 0 };
    const bad = orderProblem(o);
    if (bad) throw new Error(bad);
    // [2026-12-01] the exchange is decided here, at the moment of the order (NXT pre / after-market for NXT symbols)
    const v = await venueOf(o.code);
    o.venue = v.venue;
    const vbad = venueProblem(o, v.venue);
    if (vbad) throw new Error(vbad);
    const text = `${orderText(o, nameOf(o.code))}\n주문 시장: ${v.label}`;
    if (!(await confirmOrder(o.side === 'buy' ? '매수 주문 확인' : '매도 주문 확인', text))) throw new Error('주문을 취소했습니다 (전송하지 않음).');
    try {
      const r = await t.place(o);
      orderLog(`${t.kind} ${text} -> 접수 주문번호 ${r.no}`);
      return r;
    } catch (e) {
      orderLog(`${t.kind} ${text} -> 실패 ${errMsg(e)}`);
      throw e;
    }
  }),
);
ipcMain.handle('ord:revise', (_e, raw: Partial<ReviseReq> & { code?: string; side?: string }) =>
  ordRes(async () => {
    const t = trader();
    if (!t) throw new Error(noTrader);
    if (raw?.kind !== 'cancel' && raw?.kind !== 'revise') throw new Error('정정 / 취소를 고르세요.');
    const r: ReviseReq = {
      no: String(raw.no || ''),
      branch: String(raw.branch || ''),
      kind: raw.kind,
      type: asOrderType(raw.type),
      price: Number(raw.price) || 0,
      qty: Number(raw.qty),
      venue: raw.venue ? String(raw.venue) : undefined,
    };
    const bad = reviseProblem(r);
    if (bad) throw new Error(bad);
    const code = String(raw.code || '');
    const name = nameOf(code) || code;
    const won = (n: number) => n.toLocaleString('ko-KR');
    const side = raw.side === 'sell' ? '매도' : '매수';
    const text = r.kind === 'cancel' ? `취소 ${name} ${side} 주문 ${r.no} 잔량 ${won(r.qty)}주` : `정정 ${name} ${side} 주문 ${r.no} 잔량 ${won(r.qty)}주 -> ${won(r.price)}원`;
    if (!(await confirmOrder(r.kind === 'cancel' ? '주문 취소 확인' : '주문 정정 확인', text))) throw new Error('전송하지 않았습니다.');
    try {
      const res = await t.revise(r);
      orderLog(`${t.kind} ${text} -> 접수 주문번호 ${res.no}`);
      return res;
    } catch (e) {
      orderLog(`${t.kind} ${text} -> 실패 ${errMsg(e)}`);
      throw e;
    }
  }),
);
ipcMain.handle('ord:cancelAll', () =>
  ordRes(async () => {
    const t = trader();
    if (!t) throw new Error(noTrader);
    const list = await t.openOrders();
    if (!list.length) return { total: 0, cancelled: 0, remaining: 0, failed: [] as string[] };
    const won = (n: number) => n.toLocaleString('ko-KR');
    const lines = list.slice(0, 15).map((o) => `- ${o.name || o.code}(${o.code}) ${o.side === 'sell' ? '매도' : '매수'} ${!orderNeedsPrice(o.type) ? ORDER_TYPE_KO[o.type] : `${won(o.price)}원`} 잔량 ${won(o.remain)}주 (주문 ${o.no})`);
    if (list.length > 15) lines.push(`외 ${list.length - 15}건`);
    const summary = `총 ${list.length}건의 미체결 주문을 모두 취소합니다.\n\n${lines.join('\n')}`;
    const skipConfirm = backend?.kind === 'demo' && process.env.HTSH_ORDER_NOCONFIRM === '1';
    if (!skipConfirm) {
      if (!win || win.isDestroyed()) throw new Error('전송하지 않았습니다.');
      const st = orderState();
      const where = st.mode === 'demo' ? '데모 계좌 (실제 주문 아님)' : `${st.env === 'real' ? '실전' : '모의'} 계좌 ${st.account}`;
      const r = await dialog.showMessageBox(win, {
        type: 'warning',
        title: '미체결 전체 취소 확인',
        message: summary,
        detail: `${where}\n\n모든 미체결 주문의 잔량을 취소할까요?`,
        buttons: ['전체 취소 실행', '돌아가기'],
        defaultId: 1,
        cancelId: 1,
        noLink: true,
      });
      if (r.response !== 0) throw new Error('전송하지 않았습니다.');
    }
    let cancelled = 0;
    const failed: string[] = [];
    for (const o of list) {
      try {
        const res = await t.revise({ no: o.no, branch: o.branch, kind: 'cancel', type: o.type, price: 0, qty: o.remain, venue: o.venue });
        cancelled++;
        orderLog(`${t.kind} 일괄취소 ${o.name || o.code} 주문 ${o.no} 잔량 ${won(o.remain)}주 -> 접수 주문번호 ${res.no}`);
      } catch (e) {
        const msg = errMsg(e);
        failed.push(`${o.name || o.code}(${o.no}): ${msg}`);
        orderLog(`${t.kind} 일괄취소 ${o.name || o.code} 주문 ${o.no} -> 실패 ${msg}`);
      }
    }
    const afterList = await t.openOrders().catch(() => []);
    return { total: list.length, cancelled, remaining: afterList.length, failed };
  }),
);

ipcMain.handle('mkt:call', (_e, method: Method, ...args: unknown[]) => callMarket(method, args));
/** one market call - the renderer's (mkt:call) and a guest's (GuestHost): only the METHODS above, arguments checked */
async function callMarket(method: Method, args: unknown[]): Promise<Res<unknown>> {
  if (!backend) return { ok: false, error: '로그인하세요.' };
  if (!METHODS.includes(method)) return { ok: false, error: `허용되지 않은 호출: ${method}` };
  const first = args[0];
  if ((method === 'quote' || method === 'orderbook' || method === 'trades' || method === 'daily' || method === 'investor' || method === 'investorDaily' || method === 'investorIntraday' || method === 'info' || method === 'news') && !isCode(String(first))) {
    return { ok: false, error: '종목 코드 형식 오류' };
  }
  if ((method === 'indexInvestor' || method === 'indexProgram' || method === 'indexProgramToday' || method === 'indexSectors' || method === 'indexBreadth' || method === 'indexAmounts' || method === 'expIndex' || method === 'viList' || method === 'sectorReturns') && !(String(first) in INDEX_INV_MARKET)) return { ok: false, error: '지수 코드 형식 오류' };
  if (method === 'ticks' && !isCode(String((first as { code?: unknown })?.code))) return { ok: false, error: '종목 코드 형식 오류' };
  try {
    // screen tests: HTSH_DEMO_DELAY=<ms> slows the demo backend down to network-like latency
    const delay = backend.kind === 'demo' ? Number(process.env.HTSH_DEMO_DELAY) || 0 : 0;
    if (delay) await new Promise((r) => setTimeout(r, delay));
    const fn = backend[method] as (...a: unknown[]) => Promise<unknown>;
    return { ok: true, data: await fn.apply(backend, args) };
  } catch (e) {
    return { ok: false, error: errMsg(e), code: (e as KisError).code };
  }
}

// ---- [2026-11-23] guest mode ----
ipcMain.handle('auth:guest', async (_e, req: { url?: string; password?: string; remember?: boolean; useSaved?: boolean }) => {
  closeSession();
  try {
    const saved = req.useSaved ? savedGuest() : null;
    if (req.useSaved && !saved) throw new Error('저장된 호스트가 없습니다.');
    const url = normalizeHostUrl(saved ? saved.url : String(req.url || ''));
    const password = saved ? saved.password : String(req.password || '');
    if (!url) throw new Error('호스트 주소를 확인하세요 (예: 192.168.0.10 또는 192.168.0.10:47800).');
    if (!password) throw new Error('암호를 입력하세요.');
    const r = new RemoteMarket(url, password);
    const info = await r.hello();
    if (info?.app !== 'AutoBotHtsH') throw new Error('AutoBotHtsH 호스트가 아닙니다.');
    if (info.mode !== 'kis') throw new Error('호스트 PC의 AutoBotHtsH가 KIS에 로그인되어 있지 않습니다.');
    backend = r;
    guestEnv = info.env === 'paper' ? 'paper' : 'real';
    if (!saved) rememberGuest(req.remember ? { url, password } : null);
    log(`[auth] 게스트 접속 (${url}, 호스트 v${info.version})`);
    void master.ensure().then(() => send('auth:state', authState()));
    return { ok: true, data: authState() };
  } catch (e) {
    closeSession();
    return { ok: false, error: errMsg(e) };
  }
});
ipcMain.handle('auth:guestForget', () => (rememberGuest(null), authState()));

const guestHost = new GuestHost({
  // guests are served only from this PC's own KIS login (a guest or demo PC does not relay)
  call: (method, args) => (backend?.kind === 'kis' ? callMarket(method as Method, args) : Promise.resolve({ ok: false as const, error: '호스트 PC의 AutoBotHtsH가 KIS에 로그인되어 있지 않습니다.' })),
  info: () => ({ app: 'AutoBotHtsH', version: versionLabel(), mode: backend?.kind || null, env: client?.env || 'real' }),
  log,
});
function guestHostState() {
  const c = guestHostCfg();
  return { ...guestHost.status(), enabled: !!c?.enabled, port: c?.port || GUEST_PORT_DEFAULT, hasPassword: !!c?.password, passMin: GUEST_PASS_MIN, addresses: lanAddresses() };
}
async function applyGuestHost(): Promise<void> {
  const c = guestHostCfg();
  if (c?.enabled && c.password) await guestHost.start(c.port, c.password);
  else await guestHost.stop();
}
ipcMain.handle('guest:hostState', () => guestHostState());
ipcMain.handle('guest:hostSave', async (_e, req: { enabled?: boolean; port?: number; password?: string }) => {
  try {
    const cur = guestHostCfg();
    const port = Math.round(Number(req.port)) || cur?.port || GUEST_PORT_DEFAULT;
    if (port < 1024 || port > 65535) throw new Error('포트는 1024 ~ 65535 사이로 입력하세요.');
    const password = req.password ? String(req.password) : cur?.password || '';
    if (req.enabled && password.length < GUEST_PASS_MIN) throw new Error(`암호는 ${GUEST_PASS_MIN}자 이상으로 정하세요.`);
    saveGuestHostCfg({ enabled: !!req.enabled, port, password });
    await applyGuestHost();
    return { ok: true, data: guestHostState() };
  } catch (e) {
    return { ok: false, error: errMsg(e) };
  }
});

ipcMain.handle('master:search', async (_e, q: string) => master.search(String(q || ''), 30));
ipcMain.handle('master:get', (_e, code: string) => master.get(String(code)) || DEMO_MASTER.find((m) => m.code === code) || null);
ipcMain.handle('master:refresh', async () => {
  await master.ensure(true);
  return authState().master;
});

// renderer tr|code -> TR actually subscribed (combined KRX + NXT for NXT symbols on the real server); kept for the session so
// subscribe / unsubscribe of the same key always hit the same TR and run in order
const rtRoutes = new Map<string, Promise<string>>();
function rtRoute(tr: string, code: string): Promise<string> {
  const k = `${tr}|${code}`;
  let p = rtRoutes.get(k);
  if (!p) {
    const un = WS_COMBINED[tr as WsTr];
    p = un && backend instanceof KisMarket && client?.env === 'real' ? backend.isNxt(code).then((nxt) => (nxt ? un : tr)) : Promise.resolve(tr);
    rtRoutes.set(k, p);
  }
  return p;
}
ipcMain.on('rt:sub', (_e, tr: string, code: string) => {
  if (!isCode(code)) return;
  const f = feed;
  void rtRoute(tr, code).then((t) => {
    try {
      f?.subscribe(t, code);
    } catch (e) {
      log(`[rt] ${errMsg(e)}`);
    }
  });
});
ipcMain.on('rt:unsub', (_e, tr: string, code: string) => {
  const f = feed;
  void rtRoute(tr, code).then((t) => f?.unsubscribe(t, code));
});
ipcMain.handle('app:log', () => logLines.slice(-200));

// ---- [2026-11-19] chart data on disk (%APPDATA%\htsh\chartcache), written in the background and on quit ----
let chartDiskInst: ChartDiskCache | null = null;
function chartDisk(): ChartDiskCache {
  return (chartDiskInst ??= new ChartDiskCache());
}
app.on('before-quit', () => chartDiskInst?.flush());

// ---- watchlist file + picks files (%APPDATA%\htsh\watchlist) ----
ipcMain.handle('watch:load', () => loadWatchFile());
ipcMain.handle('watch:save', (_e, w: WatchFile) => {
  try {
    if (w && Array.isArray(w.groups)) saveWatchFile({ groups: w.groups, imported: w.imported || {} });
    return true;
  } catch (e) {
    log(`watchlist save failed: ${(e as Error).message}`);
    return false;
  }
});
ipcMain.handle('watch:picks', () => {
  try {
    return scanPicks();
  } catch {
    return [];
  }
});
ipcMain.handle('watch:dir', () => watchDir());
ipcMain.handle('watch:openDir', () => {
  scanPicks(); // creates the folder when it is not there yet
  return shell.openPath(watchDir());
});

// ---- [2026-11-21] rebound watcher: watchlist tab "TEST", detection + popup only ----
const history = new ReboundHistory(() => send('rebound:unread', history.unread()));
const kakao = new KakaoTalk(log);
const popups = new AlertPopups(
  // [2026-12-04] (user 2026-12-04) 열기 = the rebound window's history with this alert picked (the test popup: the chart, as before)
  (code, id) => {
    send('rebound:open', { code, id });
    if (win && !win.isDestroyed()) {
      if (win.isMinimized()) win.restore();
      win.focus();
    }
  },
  (id) => history.markRead([id]),
);
const stockLink = (code: string) => `https://m.stock.naver.com/domestic/stock/${code}/total`;
const momentumPopupCodes = new Set<string>();
let momentumPopupDay = '';
/** an alert: kept in the history, shown as a popup and (alert.kakao) sent to the user's KakaoTalk */
function raiseAlert(a: AlertInfo, cfg: typeof rebound.config): void {
  const item = history.add(a);
  // [2026-12-08] (user 2026-12-08: 반등감시 매수 확률 구간별) the Edge AI probability of the symbol at this moment, kept with the alert
  void edgeProbNow(a.code).then((p) => p && history.setProb(item.id, p.prob, p.at), () => undefined);
  // [2026-12-04] (user 2026-12-04) a reference kind (모멘텀 전환): the history only - a popup when its own option says so, no KakaoTalk
  const ref = isReference(a.res);
  const day = new Date(a.at + 9 * 3600000).toISOString().slice(0, 10);
  if (day !== momentumPopupDay) {
    momentumPopupDay = day;
    momentumPopupCodes.clear();
  }
  if (!ref || (cfg.setups.momentum.popup && !momentumPopupCodes.has(a.code))) {
    popups.show(a, ref ? { ...cfg, alert: { ...cfg.alert, sound: false } } : cfg, item.id);
    if (ref) momentumPopupCodes.add(a.code);
  }
  if (ref || !cfg.alert.kakao) return;
  kakao.send(alertSummary(a), stockLink(a.code)).then(
    () => history.setKakao(item.id, 'sent'),
    (e) => history.setKakao(item.id, 'failed', errMsg(e)),
  );
}
const rebound = new ReboundWatcher({
  // demo prices are made up: no watching there (HTSH_REBOUND_DEMO=1 for screen tests)
  backend: () => (backend && (backend.kind === 'kis' || backend.kind === 'guest' || process.env.HTSH_REBOUND_DEMO === '1') ? backend : null),
  master,
  log,
  alert: (a, cfg) => raiseAlert(a, cfg),
  status: (s) => send('rebound:status', s),
});
ipcMain.handle('rebound:status', () => rebound.status);
ipcMain.handle('rebound:enable', (_e, on: boolean) => {
  rebound.setEnabled(!!on);
  return rebound.status;
});
ipcMain.handle('rebound:config', () => {
  rebound.loadConfig();
  return rebound.config;
});
ipcMain.handle('rebound:saveConfig', (_e, cfg: unknown) => ({ config: rebound.saveConfig(cfg), status: rebound.status }));
ipcMain.handle('rebound:refresh', () => rebound.refreshTab());
ipcMain.handle('rebound:test', () => popups.show(sampleAlert(rebound.config), rebound.config));
// ---- [2026-11-22] alert history + unread count ----
ipcMain.handle('rebound:history', () => history.list());
ipcMain.handle('rebound:unread', () => history.unread());
ipcMain.handle('rebound:historyRead', (_e, ids: string[] | null) => history.markRead(Array.isArray(ids) ? ids.map(String) : null));
ipcMain.handle('rebound:historyRemove', (_e, ids: string[] | null) => history.remove(Array.isArray(ids) ? ids.map(String) : null));
ipcMain.handle('rebound:historyPopup', (_e, id: string) => {
  const item = history.get(String(id));
  if (item) popups.show(item, { ...rebound.config, alert: { ...rebound.config.alert, sound: false } }, item.id);
});
// ---- [2026-11-22] KakaoTalk "나에게 보내기" (keys and tokens stay in the main process) ----
const kakaoRun = async (fn: () => Promise<unknown> | unknown): Promise<{ ok: boolean; state: KakaoState; error?: string }> => {
  try {
    await fn();
    return { ok: true, state: kakao.state() };
  } catch (e) {
    return { ok: false, state: kakao.state(), error: errMsg(e) };
  }
};
ipcMain.handle('rebound:kakaoState', () => kakao.state());
ipcMain.handle('rebound:kakaoSave', (_e, a: { restKey?: string; clientSecret?: string; redirectUri?: string }) =>
  kakaoRun(() => kakao.saveApp({ restKey: typeof a?.restKey === 'string' ? a.restKey : '', clientSecret: typeof a?.clientSecret === 'string' ? a.clientSecret : undefined, redirectUri: typeof a?.redirectUri === 'string' ? a.redirectUri : '' })),
);
ipcMain.handle('rebound:kakaoLogin', () => kakaoRun(() => kakao.login(win && !win.isDestroyed() ? win : null)));
ipcMain.handle('rebound:kakaoLogout', () => kakaoRun(() => kakao.logout()));
// [2026-11-22] login files for the bot's own sender (AutoBot g007): the scan job mails the picks and sends them to KakaoTalk
ipcMain.handle('rebound:kakaoBotFiles', () => kakaoRun(() => kakao.exportForBot(win && !win.isDestroyed() ? win : null)));
ipcMain.handle('rebound:kakaoTest', () => kakaoRun(() => kakao.send(`[AutoBotHtsH] 카카오톡 연결 테스트\n${alertSummary(sampleAlert(rebound.config))}`, stockLink('005930'))));
ipcMain.handle('rebound:openDir', () => {
  rebound.loadConfig(); // creates the folder and the config file when they are not there yet
  return shell.openPath(reboundDir());
});

// ---- [2026-12-12] #3 bot & order event notifications (opt-in popup + KakaoTalk) ----
const botNotifier = new BotNotifier({
  kakao,
  log,
  onOpen: () => {
    if (win && !win.isDestroyed()) {
      if (win.isMinimized()) win.restore();
      win.focus();
    }
  },
});
setBotAlertHook({
  onControl: (c) => botNotifier.onControl(c as Parameters<typeof botNotifier.onControl>[0]),
  onSnapshot: (s, live) => botNotifier.onSnapshot(s, live),
});
ipcMain.handle('botAlert:config', () => botNotifier.getConfig());
ipcMain.handle('botAlert:save', (_e, raw: unknown) => botNotifier.saveConfig(raw));
ipcMain.handle('botAlert:history', () => botNotifier.getHistory());
ipcMain.handle('botAlert:historyClear', () => botNotifier.clearHistory());
ipcMain.handle('botAlert:test', () => botNotifier.testAlert());
ipcMain.on('botAlert:lossCfg', (_e, enabled: boolean, limitKrw: number) => botNotifier.setLossLimit(enabled, limitKrw));
ipcMain.handle('botAlert:notify', (_e, ev: unknown) => {
  const r = ev && typeof ev === 'object' ? (ev as Record<string, unknown>) : null;
  if (!r || typeof r.id !== 'string' || typeof r.key !== 'string' || typeof r.title !== 'string' || typeof r.detail !== 'string') return;
  botNotifier.notifyExternal({
    id: r.id,
    key: r.key,
    kind: r.kind === 'botStop' || r.kind === 'dailyLossWarn' || r.kind === 'orderFail' || r.kind === 'profitReach' || r.kind === 'swingPick' ? r.kind : 'tradeFill',
    at: Number.isFinite(Number(r.at)) ? Number(r.at) : Date.now(),
    code: typeof r.code === 'string' && /^[0-9A-Z]{6}$/.test(r.code) ? r.code : undefined,
    title: r.title.slice(0, 120),
    detail: r.detail.slice(0, 240),
    severity: r.severity === 'error' || r.severity === 'warn' ? r.severity : 'info',
  });
});

// ---- [2026-12-24] multi-source stock news/disclosure viewer, analyzer & alert watcher ----
const newsWatcher = new NewsWatcher({
  backend: () => (backend && (backend.kind === 'kis' || backend.kind === 'guest' || process.env.HTSH_DEMO === '1') ? backend : null),
  master,
  kakao,
  holdings: () => {
    const s = botNotifier.latestLiveSnapshot();
    if (!s?.symbols) return [];
    return s.symbols.filter((sym) => (sym.position && sym.position.qty > 0) || !!sym.held).map((sym) => sym.code);
  },
  log,
  onStatus: (st) => send('news:status', st),
  onAlert: (ev) => send('news:alert', ev),
  onOpen: (code, id) => {
    send('news:open', { code, id });
    if (win && !win.isDestroyed()) {
      if (win.isMinimized()) win.restore();
      win.focus();
    }
  },
});
ipcMain.handle('news:feed', (_e, code: string, webOnly?: boolean) => (isCode(String(code)) ? newsWatcher.getFeed(String(code), !!webOnly) : { items: [], sources: { kis: 0, naverNews: 0, naverNotice: 0 } }));
ipcMain.handle('news:detail', (_e, item: NewsItem, forceGemini?: boolean) => newsWatcher.getDetail(item, !!forceGemini));
ipcMain.handle('news:flow', (_e, code: string) => (isCode(String(code)) ? newsWatcher.getFlow(String(code)) : { summary: '수급 데이터 없음' }));
ipcMain.handle('news:config', () => newsWatcher.getConfig());
ipcMain.handle('news:saveConfig', (_e, raw: unknown) => ({ config: newsWatcher.saveConfig(raw), status: newsWatcher.getStatus() }));
ipcMain.handle('news:saveGeminiKey', (_e, key: string) => {
  try {
    return { ok: true, status: newsWatcher.saveGeminiKey(String(key ?? '')) };
  } catch (e) {
    return { ok: false, error: errMsg(e), status: newsWatcher.getStatus() };
  }
});
ipcMain.handle('news:status', () => newsWatcher.getStatus());
ipcMain.handle('news:enable', (_e, on: boolean) => newsWatcher.setEnabled(!!on));
ipcMain.handle('news:history', () => newsWatcher.getHistory());
ipcMain.handle('news:historyRead', (_e, ids: string[] | null) => newsWatcher.markRead(Array.isArray(ids) ? ids.map(String) : null));
ipcMain.handle('news:historyRemove', (_e, ids: string[] | null) => newsWatcher.removeHistory(Array.isArray(ids) ? ids.map(String) : null));
ipcMain.handle('news:test', () => newsWatcher.testAlert());
ipcMain.handle('news:openExternal', (_e, url: string) => {
  if (typeof url === 'string' && /^https:\/\//.test(url)) return shell.openExternal(url);
  return undefined;
});

// ---- [2026-12-29] stock info window: company profile from public pages (no KIS call, no login needed) ----
const profiles = new StockProfiles({ themePath: () => join(app.getPath('userData'), 'cache', 'themes.json'), log });
const profileRes = async <T>(f: () => Promise<T>): Promise<Res<T>> => {
  try {
    return { ok: true, data: await f() };
  } catch (e) {
    return { ok: false, error: errMsg(e) };
  }
};
ipcMain.handle('profile:get', (_e, code: string, force?: boolean) => (isCode(String(code)) ? profileRes(() => profiles.get(String(code), !!force)) : { ok: false, error: '종목 코드 형식 오류' }));
ipcMain.handle('profile:themes', (_e, code: string) => (isCode(String(code)) ? profileRes(() => profiles.themesOf(String(code))) : { ok: false, error: '종목 코드 형식 오류' }));
ipcMain.handle('profile:ai', (_e, facts: string) =>
  profileRes(() => {
    const key = newsWatcher.getGeminiKey();
    if (!key) throw new Error('뉴스 설정에 Gemini API 키가 없습니다.');
    return summarizeProfile(key, newsWatcher.getConfig().geminiModel, String(facts || '').slice(0, 9000));
  }),
);

// ---- [2026-12-12] #7 target price alerts (notification only, no auto-order) ----
const priceAlerts = new PriceAlertStore(log);
ipcMain.handle('priceAlert:list', () => priceAlerts.list());
ipcMain.handle('priceAlert:add', (_e, req: { code?: string; name?: string; dir?: PriceAlertDir; target?: number }) => {
  const rules = priceAlerts.add({
    code: String(req?.code || ''),
    name: String(req?.name || req?.code || ''),
    dir: req?.dir === 'below' ? 'below' : 'above',
    target: Number(req?.target),
  });
  return rules;
});
ipcMain.handle('priceAlert:remove', (_e, id: string) => priceAlerts.remove(String(id || '')));
ipcMain.handle('priceAlert:toggle', (_e, id: string, enabled: boolean) => priceAlerts.toggle(String(id || ''), !!enabled));
let priceAlertTimer: NodeJS.Timeout | null = null;
async function pollPriceAlerts(): Promise<void> {
  if (!backend || (backend.kind !== 'kis' && backend.kind !== 'demo')) return;
  const now = Date.now();
  const codes = priceAlerts
    .activeCodes()
    .filter((c) => now - (lastRtPriceAt.get(c) || 0) >= 25_000)
    .slice(0, 10);
  if (!codes.length) return;
  const prices: Record<string, number> = {};
  for (const c of codes) {
    try {
      const q = await backend.quote(c);
      if (q && q.price > 0) prices[c] = q.price;
    } catch {
      /* skip failing quote */
    }
  }
  checkPriceAlerts(prices);
}

// ---- [2026-12-15] bot holding profit alerts (user 2026-12-15: take small profits of the bot's VWAP buys by hand) ----
// KIS only (demo prices are made up), a fresh live snapshot of today, realtime prices first, at most PROFIT_QUOTES_PER_TICK REST quotes
// per tick in turn (a holding whose levels all alerted is not asked), the alerted keys kept for the day (a restart does not repeat)
const PROFIT_TICK_MS = 20_000;
const PROFIT_QUOTES_PER_TICK = 6;
const PROFIT_RT_FRESH_MS = 20_000;
const PROFIT_FROM_SEC = 8 * 3600; // KST 08:00 - 20:00 (NXT hours included)
const PROFIT_TO_SEC = 20 * 3600;
let profitTimer: NodeJS.Timeout | null = null;
let profitBusy = false;
let profitTurn = 0;
let profitFired: { date: string; keys: Set<string> } = { date: '', keys: new Set() };
const profitFiredPath = () => join(app.getPath('userData'), 'profit-alerts-fired.json');
function profitFiredFor(date: string): Set<string> {
  if (profitFired.date === date) return profitFired.keys;
  let keys = new Set<string>();
  try {
    const raw = JSON.parse(readFileSync(profitFiredPath(), 'utf8')) as { date?: string; keys?: unknown };
    if (raw.date === date && Array.isArray(raw.keys)) keys = new Set(raw.keys.map(String));
  } catch {
    /* none yet */
  }
  profitFired = { date, keys };
  return keys;
}
function saveProfitFired(): void {
  try {
    writeFileSync(profitFiredPath(), JSON.stringify({ date: profitFired.date, keys: [...profitFired.keys] }), 'utf8');
  } catch (e) {
    log(`[profit-alert] 기록 저장 실패: ${errMsg(e)}`);
  }
}
async function profitTick(): Promise<void> {
  const be = backend;
  if (profitBusy || !be || be.kind !== 'kis') return;
  const cfg = botNotifier.getConfig();
  if (!cfg.enabled || !cfg.kinds.profitReach || !cfg.profitPcts.length) return;
  const sec = kstSecondOfDay(Date.now());
  if (sec < PROFIT_FROM_SEC || sec >= PROFIT_TO_SEC) return;
  const snap = botNotifier.latestLiveSnapshot();
  if (!snap) return;
  const fired = profitFiredFor(snap.date);
  const open = profitCandidates(snap, cfg.profitScope).filter((c) => cfg.profitPcts.some((l) => !fired.has(profitKey(snap.date, c, l))));
  if (!open.length) return;
  const cfgSig = JSON.stringify([cfg.enabled, cfg.kinds.profitReach, cfg.profitScope, cfg.profitPcts]);
  profitBusy = true;
  try {
    // (Codex 83) a price belongs to the holding it was asked for (code + its first buy): a holding sold and bought again while the
    // quotes came in is not priced with it; a realtime price counts only when it came after that buy
    const got: Map<string, { buyTs: number; lastBuyTs: number; buyPrice: number; qty: number; px: number; at: number }> = new Map();
    const lotOf = (c: (typeof open)[number]) => ({ buyTs: c.buyTs, lastBuyTs: c.lastBuyTs, buyPrice: c.buyPrice, qty: c.qty });
    const now = Date.now();
    const rest: typeof open = [];
    for (const c of open) {
      const rt = lastRtPrice.get(c.code);
      const at = lastRtPriceAt.get(c.code) || 0;
      if (rt && now - at < PROFIT_RT_FRESH_MS && at >= c.lastBuyTs) got.set(c.code, { ...lotOf(c), px: rt, at });
      else rest.push(c);
    }
    type Got = Map<string, { buyTs: number; lastBuyTs: number; buyPrice: number; qty: number; px: number; at: number }>;
    // decide on the state of now: same day, same settings (a change while asking drops the rest of this turn), the same holdings.
    // (Codex 87) called for the realtime prices and then right after each REST answer, so no price waits for the later quotes
    const decide = (part: Got): boolean => {
      const cur = botNotifier.latestLiveSnapshot();
      const cfgNow = botNotifier.getConfig();
      if (!cur || cur.date !== snap.date || backend !== be) return false;
      if (!cfgNow.enabled || JSON.stringify([cfgNow.enabled, cfgNow.kinds.profitReach, cfgNow.profitScope, cfgNow.profitPcts]) !== cfgSig) return false;
      const cands = profitCandidates(cur, cfgNow.profitScope);
      // (Codex 85/86) every price is checked again now: a newer realtime price (after the lot's last buy) replaces it, and a price
      // older than PROFIT_RT_FRESH_MS is not used (asked again next turn)
      const at = Date.now();
      for (const [code, g] of part) {
        const px = pickProfitPrice(g, lastRtPrice.get(code), lastRtPriceAt.get(code) || 0, at, PROFIT_RT_FRESH_MS);
        if (px == null) part.delete(code);
        else g.px = px;
      }
      const prices: Record<string, number> = {};
      for (const c of cands) {
        const g = part.get(c.code);
        // the same lot as when asked: first and last buy, cost and quantity (a buy or a sell in between: asked again next turn)
        if (g && g.buyTs === c.buyTs && g.lastBuyTs === c.lastBuyTs && g.buyPrice === c.buyPrice && g.qty === c.qty) prices[c.code] = g.px;
      }
      if (!Object.keys(prices).length) return true;
      const events = detectProfitAlerts(cur.date, cands.filter((c) => c.code in prices), prices, cfgNow.profitPcts, fired);
      if (events.length) saveProfitFired();
      for (const ev of events) botNotifier.notifyExternal(ev);
      return true;
    };
    if (got.size && !decide(got)) return;
    const start = rest.length ? profitTurn % rest.length : 0;
    const ask = [...rest.slice(start), ...rest.slice(0, start)].slice(0, PROFIT_QUOTES_PER_TICK);
    profitTurn += ask.length;
    for (const c of ask) {
      // (Codex 88) a REST price is as old as its request: a realtime price that came while it was asked is newer, and an answer
      // that took PROFIT_RT_FRESH_MS or longer is not used. (Codex 89) a failed / empty answer still lets a realtime price that came
      // during the request be judged (px 0 is never used by itself)
      const askedAt = Date.now();
      let px = 0;
      try {
        const q = await be.quote(c.code);
        if (q && q.price > 0) px = q.price;
      } catch {
        /* a failing quote - asked again in a later turn */
      }
      if (backend !== be) return; // logged out / switched while asking: the answers are not used
      if (!decide(new Map([[c.code, { ...lotOf(c), px, at: askedAt }]]))) return;
    }
  } finally {
    profitBusy = false;
  }
}

// ---- window ----
function versionLabel(): string {
  try {
    const line = readFileSync(join(app.getAppPath(), 'version.txt'), 'utf8')
      .split(/\r?\n/)
      .map((s) => s.trim())
      .find((s) => s && !s.startsWith('#'));
    const m = /^v?(\d+\.\d+\.\d+_\d{3})$/.exec(line || '');
    if (m) return `v${m[1]}`;
  } catch {
    /* fall back */
  }
  return `v${app.getVersion()}`;
}
ipcMain.on('get-app-version', (e) => (e.returnValue = versionLabel()));
// [2026-11-27] window.alert / window.confirm of the renderer are shown here as a message box of the main process. Electron's own
// alert / confirm leave the page without keyboard focus on Windows: after one of them no text box took any typing (symbol box of the
// chart / quote windows) until the window was left and entered again. Synchronous like the originals (sendSync).
ipcMain.on('dialog:native', (e, kind: string, text: string) => {
  const w = BrowserWindow.fromWebContents(e.sender);
  const confirm = kind === 'confirm';
  const opts = {
    type: (confirm ? 'question' : 'info') as 'question' | 'info',
    buttons: confirm ? ['확인', '취소'] : ['확인'],
    defaultId: 0,
    cancelId: confirm ? 1 : 0,
    noLink: true,
    title: app.getName(),
    message: String(text ?? ''),
  };
  let r = 1;
  try {
    r = w && !w.isDestroyed() ? dialog.showMessageBoxSync(w, opts) : dialog.showMessageBoxSync(opts);
  } catch {
    r = 1;
  }
  if (w && !w.isDestroyed()) w.webContents.focus();
  e.returnValue = confirm ? r === 0 : true;
});

// [2026-12-02] (user 2026-12-02: window sizes did not survive a restart) the app window's place / size / maximized state is kept in
// userData/window-state.json - it opened at 1600 x 980 every time, and the windows inside were laid out in that smaller area
type WinState = { x: number; y: number; width: number; height: number; max: boolean };
const winStateFile = () => join(app.getPath('userData'), 'window-state.json');
function loadWinState(): WinState | null {
  try {
    const s = JSON.parse(readFileSync(winStateFile(), 'utf8')) as WinState;
    if (![s.x, s.y, s.width, s.height].every(Number.isFinite) || s.width < 400 || s.height < 300) return null;
    // only when the place is still on a screen (a monitor may be gone)
    const wa = screen.getDisplayMatching({ x: s.x, y: s.y, width: s.width, height: s.height }).workArea;
    const ix = Math.min(s.x + s.width, wa.x + wa.width) - Math.max(s.x, wa.x);
    const iy = Math.min(s.y + s.height, wa.y + wa.height) - Math.max(s.y, wa.y);
    return ix >= 200 && iy >= 100 ? s : null;
  } catch {
    return null;
  }
}
function saveWinState(w: BrowserWindow): void {
  try {
    const b = w.getNormalBounds();
    writeFileSync(winStateFile(), JSON.stringify({ x: b.x, y: b.y, width: b.width, height: b.height, max: w.isMaximized() }), 'utf8');
  } catch {
    /* optional */
  }
}

function createWindow(): void {
  const ws = loadWinState();
  win = new BrowserWindow({
    ...(ws ? { x: ws.x, y: ws.y, width: ws.width, height: ws.height } : { width: 1600, height: 980 }),
    minWidth: 1024,
    minHeight: 640,
    backgroundColor: '#101114',
    title: 'AutoBotHtsH',
    frame: false,
    icon: join(app.getAppPath(), 'resources', 'icon.png'),
    webPreferences: { preload: join(__dirname, '../preload/index.js'), contextIsolation: true, nodeIntegration: false, sandbox: true },
  });
  const w = win;
  if (ws?.max) w.maximize();
  w.on('close', () => saveWinState(w));
  w.on('maximize', () => w.webContents.send('win-maximized-changed', true));
  w.on('unmaximize', () => w.webContents.send('win-maximized-changed', false));
  w.on('closed', () => {
    rebound.stop();
    newsWatcher.stop();
    newsWatcher.closeAll();
    popups.closeAll(); // popups are windows too: left open they would keep the app from quitting
    botNotifier.closeAll();
  });
  w.webContents.setWindowOpenHandler(({ url }) => {
    if (/^https:\/\//.test(url)) void shell.openExternal(url);
    return { action: 'deny' };
  });
  w.webContents.on('render-process-gone', (_e, details) => {
    try {
      appendFileSync(
        join(app.getPath('userData'), 'crash.log'),
        `[${new Date().toISOString()}] render-process-gone reason=${details.reason} exitCode=${details.exitCode}\n`
      );
    } catch {
      // ignore crash log failure
    }
    if (details.reason !== 'clean-exit' && !w.isDestroyed()) {
      setTimeout(() => {
        if (!w.isDestroyed()) w.webContents.reload();
      }, 200);
    }
  });
  if (process.env.ELECTRON_RENDERER_URL) void w.loadURL(process.env.ELECTRON_RENDERER_URL);
  else void w.loadFile(join(__dirname, '../renderer/index.html'));
  attachBotWindow(w);
}

const appRequire = createRequire(join(app.getAppPath(), 'package.json'));
const { initUpdater } = appRequire('./updater.js');
initUpdater({ productName: 'AutoBotHtsH', getMainWindow: () => win, getVersionLabel: versionLabel });
const { initAppAbout } = appRequire('./app-about.js');
initAppAbout({ productName: 'AutoBotHtsH' });

Menu.setApplicationMenu(null);
const senderWin = (e: Electron.IpcMainEvent | Electron.IpcMainInvokeEvent) => BrowserWindow.fromWebContents(e.sender);
ipcMain.on('win-minimize', (e) => senderWin(e)?.minimize());
ipcMain.on('win-toggle-maximize', (e) => {
  const x = senderWin(e);
  if (x) x.isMaximized() ? x.unmaximize() : x.maximize();
});
ipcMain.on('win-close', (e) => senderWin(e)?.close());
ipcMain.handle('win-is-maximized', (e) => !!senderWin(e)?.isMaximized());

void app.whenReady().then(() => {
  if (!singleLock) return;   // [2026-12-08] a second instance never opens a window
  // [2026-11-30] Windows notifications from the renderer (index window alerts) need the installer's AppUserModelID
  if (process.platform === 'win32') app.setAppUserModelId('kr.xgraph.autobothtsh');
  createWindow();
  rebound.start();
  newsWatcher.start();
  if (priceAlertTimer) clearInterval(priceAlertTimer);
  priceAlertTimer = setInterval(() => void pollPriceAlerts(), 30_000);
  if (profitTimer) clearInterval(profitTimer);
  profitTimer = setInterval(() => void profitTick(), PROFIT_TICK_MS);
  void applyGuestHost();
  // HTSH_DEMO=1: start in demo mode (screen tests)
  if (process.env.HTSH_DEMO === '1') {
    const d = new DemoMarket();
    backend = d;
    feed = new DemoFeed(d, onRt, onRtStatus);
  }
});

app.on('window-all-closed', () => {
  if (priceAlertTimer) {
    clearInterval(priceAlertTimer);
    priceAlertTimer = null;
  }
  if (profitTimer) {
    clearInterval(profitTimer);
    profitTimer = null;
  }
  void guestHost.stop();
  closeSession();
  newsWatcher.stop();
  newsWatcher.closeAll();
  botNotifier.closeAll();
  botQuit();
  app.quit();
});
