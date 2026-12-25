// Update log
// - [2026-12-18] type=feat owner=copilot (user 2026-12-18) window 'rebound' is titled 반등감시 (the name of its toolbar button)
// - [2026-12-16] type=feat (user 2026-12-16) window type 'balance' 잔고 (windows/BalanceWindow.tsx)
// - [2026-12-07] type=feat (user 2026-12-07) syncAlarm: today's rebound alert symbols fill the ALARM tab (shared/watchPicks syncAlarmTab)
// - [2026-11-30] type=feat (user 2026-11-30: syncR004 also makes the scan's "Select" / "EdgeAI" / "VWAP" tabs after the date tab -
//   shared/watchPicks selectionEntries; the date tab shows the g002 picks when the server sends the selection)
// - [2026-11-24] type=feat (Window type 'watchsum' 관심종목(요약) (user 2026-11-24): 종목명 / 현재가 / 등락률 only, windows/WatchSumWindow.tsx)
// - [2026-11-06] type=feat (HtsH renderer state (zustand): login state; the MDI window list (type, position, size, z-order, minimized /
//   maximized, link group, symbol, per-window options) with focus / move / resize / arrange (cascade, tile, rows, columns, minimize /
//   restore / close all); link groups 1-4 - changing the symbol of a linked window changes every window of the same colour; realtime caches
//   per code (quote fields, order book, latest trades) fed by the main process; the layout is saved in localStorage)
// - [2026-11-06] type=feat (Watchlist groups shared by every watchlist window (htsh.watch.v1; the codes of an older watchlist window become
//   the first group), setCodeAll - one symbol for every open symbol window regardless of link colour (watchlist double click), theme
//   system / light / dark (htsh.theme, applied as <html data-theme>))
// - [2026-11-06] type=fix (Realtime trades are merged once per code and batch (addRealtimeTrades); the trade cache of a code is dropped
//   when the KST date changes (rt.tradeDay) - accumulated volumes restart every day)
// - [2026-11-06] type=fix (realtime trades go through addRealtimeTrade - a trade the REST list delivered first is not counted twice)
// - [2026-11-06] type=fix (mergeTrades: REST trade lists join the realtime trade cache (no duplicates) - tick charts fill without realtime)
// - [2026-11-19] type=feat (Watchlist groups are saved to %APPDATA%\htsh\watchlist\watchlist.json through the main process (localStorage
//   stays as a copy; on the first start the localStorage groups move into the file). syncPicks: "<...>YYYYMMDD_picks.txt" files in that
//   folder become tabs named MMDD (shared/watchPicks) - checked at start and every 30 s (user 2026-11-19))
// - [2026-11-20] type=feat (AutoBotHtsH: the AutoBotH tabs are window types 'bot-<tab>' (one window each - openBot() focuses an open
//   one); names that clash with HtsH get the 봇 prefix (봇 차트, 봇 설정·연결))
// - [2026-11-20] type=feat (fontScale: 글자 크기 (page zoom 80 - 150 %, kept per PC, applied at start); followCode: every open symbol
//   window shows the code without opening one - used for the symbol picked in a bot window)
// - [2026-11-20] type=feat (글자 크기 in points (user 2026-11-20): fontPt 8 - 14 pt (default 9 - user 2026-11-20; was 10) sets the CSS size variable --fs that every
//   font size of the app uses; the page zoom of the earlier setting is reset to 100 %)
// - [2026-11-27] type=feat (Window type 'rules': the rule-trade settings (bot RuleSettingsPanel) as an MDI window - window event 'rule-settings')
// - [2026-11-23] type=feat (Window type 'rebound' (user 2026-11-23): the rebound watcher settings / history / KakaoTalk are a normal MDI
//   window instead of a dialog over the app; opts.tab keeps the tab shown)
// - [2026-11-23] type=feat (syncR004 (user 2026-11-23): the bot's r004 after the 종목 선별 -> 감시목록 반영 job is the watchlist tab of
//   the next trading day (MMDD of the r004 header for_trading_day) at the front; refreshed when r004 changes, not made again after
//   the user deleted it until r004 changes)
// - [2026-11-20] type=feat (One window per kind (user 2026-11-20): open() focuses the open window of that kind instead of adding another
//   (a symbol window then shows the asked code); a saved layout with several windows of one kind keeps the front one)

import { rememberSymbol } from './symHistory';
import { create } from 'zustand';
import type { AuthState } from '../../preload/index';
import type { OrderBook, Quote, TradeTick } from '../../shared/kis';
import { addRealtimeTrades, mergeTrades } from '../../shared/live';
import { mergePicks, r004Entry, renamePickTabs, selectionEdits, selectionEntries, syncAlarmTab, syncSwingPaperTab, syncVrmTab, undoSelectionEdits } from '../../shared/watchPicks';
import { normalizeCustomPresets, PRESET_MAX, type LayoutPreset } from '../../shared/layoutPresets';
import { todayAlerts } from './components/AlarmMark';
import { swingPickAlert } from '../../bot/shared/botAlerts';

/** [2026-12-25] (dual-basis-swing step 7) the day whose 09:30 swing picks were alerted (also over an app restart) */
const SWING_ALERT_KEY = 'htsh.swingPickAlerted';

const METHOD_KO: Record<'rule' | 'edge' | 'vwap' | 'vrm', string> = { rule: '규칙 매매', edge: 'Edge AI 매매', vwap: 'VWAP 매매', vrm: 'VRM 매매' };
/** [2026-11-30] the edits of the selection tabs -> the bot's per-method always-include / always-exclude lists (confirmed first) */
/** returns the edits that could NOT be stored on the bot (the caller undoes exactly those in the tabs) */
async function saveSelectionEdits(edits: ReturnType<typeof selectionEdits>): Promise<ReturnType<typeof selectionEdits>> {
  if (!window.api?.targetsConfig) return [];
  // [2026-12-21] the VRM tab is the VWAP 회복 모멘텀 list itself: added = on the list, removed = off it (no always-exclude)
  const lines = edits.map((e) =>
    e.method === 'vrm'
      ? `${e.tab} 탭 -> ${METHOD_KO.vrm} 대상: ${e.add.length ? `추가 ${e.add.join(', ')}` : ''}${e.add.length && e.remove.length ? ' / ' : ''}${e.remove.length ? `항상 제외 ${e.remove.join(', ')}` : ''}`
      : `${e.tab} 탭 -> ${METHOD_KO[e.method]}: ${e.add.length ? `항상 포함 ${e.add.join(', ')}` : ''}${e.add.length && e.remove.length ? ' / ' : ''}${e.remove.length ? `항상 제외 ${e.remove.join(', ')}` : ''}`,
  );
  const vrmEdits = edits.filter((e) => e.method === 'vrm');
  if (
    !window.confirm(
      `관심종목 탭의 변경을 봇의 매매 대상에도 저장할까요?\n\n${lines.join('\n')}\n\n` +
        '저장하면 매일 장 마감 자동 구성에 계속 반영됩니다. 오늘 바로 쓰려면 이 탭의 [구성 적용]을 누르세요 (실행 중인 r003 재시작까지).\n' +
        (vrmEdits.length
          ? 'VRM 대상 = VWAP 대상 종목 + VRM 탭에서 추가한 종목 - 항상 제외한 종목 (VWAP 목록에 다시 들어와도 제외한 종목은 사지 않음). 비면 VRM 은 신규 매수하지 않습니다.\n'
          : '') +
        (vrmEdits.length
          ? '(취소하면 VRM 탭은 봇 목록으로 되돌리고, 다른 탭은 탭에서만 바뀝니다)'
          : '(취소하면 탭에서만 바뀝니다 - 다음 선별 때 탭은 새 목록으로 바뀝니다)'),
    )
  )
    return vrmEdits; // the VRM tab always shows the bot's list: an edit not saved there is undone
  const failed: string[] = [];
  const failedEdits: ReturnType<typeof selectionEdits> = [];
  for (const e of edits) {
    const patch: Record<string, unknown> = {};
    if (e.add.length) patch.include_add = { [e.method]: e.add };
    // removing a code = always exclude it from that method (it also leaves the method's always-include list);
    // [2026-12-21] VRM too (the VRM list follows the VWAP list: a VWAP code taken out of the VRM tab stays out of VRM)
    if (e.remove.length) patch.exclude_add = { [e.method]: e.remove };
    const r = await window.api.targetsConfig(patch).catch((err: unknown) => ({ ok: false, error: String(err) }) as { ok: boolean; error?: string });
    if (!r.ok) {
      failed.push(`${METHOD_KO[e.method]}: ${r.error || '저장 실패'}`);
      failedEdits.push(e);
    }
  }
  window.alert(
    failed.length
      ? `일부를 저장하지 못했습니다 - 그 변경은 탭에서 되돌렸습니다 (탭과 봇이 어긋나지 않게).\n${failed.join('\n')}`
      : '봇의 매매 대상(항상 포함 / 제외)에 저장했습니다.',
  );
  return failedEdits;
}
/** KST trading date "YYYY-MM-DD" - the trade cache of a code is dropped when it changes (accumulated volumes restart every day) */
export const kstDay = () => new Date(Date.now() + 9 * 3600000).toISOString().slice(0, 10);
import { wsToOrderBook, wsToTrade } from '../../shared/kis';

/** [2026-11-20] AutoBotH tabs (src/bot/renderer/src/store.ts Tab) as window types */
export const BOT_TABS = ['control', 'jobs', 'collector', 'method', 'pipeline', 'board', 'timeline', 'chart', 'positions', 'trades', 'paper', 'settings'] as const;
export type BotTab = (typeof BOT_TABS)[number];
export type BotWinType = `bot-${BotTab}`;
export type WinType = 'chartIndex' | 'chart' | 'quote' | 'order' | 'balance' | 'info' | 'watch' | 'watchtile' | 'watchsum' | 'rank' | 'index' | 'news' | 'rebound' | 'rules' | 'edgecfg' | 'vwapcfg' | BotWinType;
export const isBotWin = (t: WinType): t is BotWinType => t.startsWith('bot-');
export const botWinOf = (tab: BotTab): BotWinType => `bot-${tab}`;

export const BOT_TITLE: Record<BotTab, string> = {
  control: '제어',
  jobs: '데이터 작업',
  collector: '수집기',
  method: '매매 방식 현황',
  pipeline: '규칙 파이프라인',
  board: '규칙 종목 보드',
  timeline: '타임라인',
  chart: '봇 차트',
  positions: '보유 현황',
  trades: '매매 결과',
  paper: '가상 매매',
  settings: '봇 설정·연결',
};
/** bot menu groups (as the AutoBotH sidebar) */
export const BOT_GROUPS: { group: string; tabs: BotTab[] }[] = [
  { group: '운영', tabs: ['control', 'jobs', 'collector'] },
  { group: '매매 방식', tabs: ['method'] },
  { group: '분석', tabs: ['board', 'pipeline', 'timeline', 'chart', 'positions', 'trades', 'paper'] },
  { group: '시스템', tabs: ['settings'] },
];

export const WIN_TITLE: Record<WinType, string> = {
  chart: '차트',
  chartIndex: '차트+지수',
  quote: '현재가',
  order: '주문', // [2026-11-26] order window (user 2026-11-26)
  balance: '잔고', // [2026-12-16] holdings / assets window (user 2026-12-16)
  info: '종목정보',
  watch: '관심(목록)', // [2026-11-24] 관심종목 -> 관심(목록) (user 2026-11-24)
  watchtile: '관심(타일)', // [2026-11-24] shorter titles (user 2026-11-24): 관심종목(타일) -> 관심(타일)
  watchsum: '관심(요약)',
  rank: '순위',
  index: '지수',
  news: '뉴스',
  rebound: '반등감시',
  rules: '규칙 매매 세부 설정',
  edgecfg: 'Edge AI 매매 세부 설정',
  vwapcfg: 'VWAP 매매 세부 설정',
  ...(Object.fromEntries(BOT_TABS.map((t) => [botWinOf(t), BOT_TITLE[t]])) as Record<BotWinType, string>),
};

/** windows that follow a symbol (others ignore setCode) */
export const SYMBOL_WINS: WinType[] = ['chart', 'chartIndex', 'quote', 'order', 'info', 'news'];

const DEFAULT_SIZE: Record<WinType, [number, number]> = {
  chart: [760, 520],
  chartIndex: [1100, 790],
  quote: [540, 860], // [2026-12-02] the 10-level order book shown whole (QuoteWindow fits it once more if still cut)
  order: [720, 780],
  balance: [980, 560],
  info: [960, 700],
  watch: [560, 380],
  watchtile: [720, 480],
  watchsum: [330, 460],
  rank: [600, 460],
  index: [480, 360],
  news: [520, 360],
  rebound: [1360, 760],
  rules: [1180, 720],
  edgecfg: [860, 720],
  vwapcfg: [860, 720],
  // bot views were made for a full window
  ...(Object.fromEntries(BOT_TABS.map((t) => [botWinOf(t), [1180, 760]])) as Record<BotWinType, [number, number]>),
};

export const LINK_COLORS = ['', '#e5484d', '#3e9bf4', '#30a46c', '#f5a524'];

export interface Win {
  id: string;
  type: WinType;
  x: number;
  y: number;
  w: number;
  h: number;
  z: number;
  min: boolean;
  max: boolean;
  /** 0 = not linked, 1-4 = colour group */
  link: number;
  code: string;
  opts: Record<string, unknown>;
}

export interface Area {
  w: number;
  h: number;
}

export type ArrangeMode = 'cascade' | 'tile' | 'rows' | 'cols';

export interface WatchGroup {
  id: string;
  name: string;
  codes: string[];
  /** [2026-11-19] picks file the group was made from */
  src?: string;
}
export const WATCH_MAX = 60;
export type Theme = 'system' | 'light' | 'dark';

interface RtCache {
  quotes: Record<string, Partial<Quote> & { at: number }>;
  books: Record<string, OrderBook & { at: number }>;
  trades: Record<string, TradeTick[]>;
  /** KST date the cached trades of a code belong to */
  tradeDay: Record<string, string>;
}

interface State {
  auth: AuthState | null;
  wins: Win[];
  active: string | null;
  zTop: number;
  area: Area;
  rt: RtCache;
  /** last symbol chosen anywhere (new symbol windows start with it) */
  lastCode: string;
  setAuth: (a: AuthState) => void;
  setArea: (a: Area) => void;
  open: (type: WinType, init?: Partial<Pick<Win, 'code' | 'link' | 'opts'>>) => string;
  /** [2026-11-20] the window of a bot tab: focus the open one, else open it */
  openBot: (tab: BotTab) => string;
  /** [2026-11-26] the order window on a symbol, side and price (order book click of the current price window) */
  openOrder: (code: string, side: 'buy' | 'sell', price?: number) => string;
  close: (id: string) => void;
  focus: (id: string) => void;
  move: (id: string, x: number, y: number) => void;
  resize: (id: string, w: number, h: number, x?: number, y?: number) => void;
  toggleMin: (id: string) => void;
  toggleMax: (id: string) => void;
  setCode: (id: string | null, code: string) => void;
  setLink: (id: string, link: number) => void;
  setOpts: (id: string, patch: Record<string, unknown>) => void;
  arrange: (mode: ArrangeMode) => void;
  minimizeAll: () => void;
  restoreAll: () => void;
  closeAll: () => void;
  applyRt: (batch: { tr: string; code: string; rec: Record<string, string> }[]) => void;
  /** REST trade list (newest first) merged into the trade cache of `code` */
  mergeTrades: (code: string, list: TradeTick[]) => void;
  resetLayout: () => void;
  /** every open symbol window shows `code` (opens a chart when there is none) */
  setCodeAll: (code: string) => void;
  watch: WatchGroup[];
  setWatch: (groups: WatchGroup[]) => void;
  /** [2026-11-19] picks file name -> mtime when it became a tab */
  watchImported: Record<string, number | string>;
  /** [2026-11-19] read the watchlist file (once, at start); before that, changes are kept in localStorage only */
  initWatch: () => Promise<void>;
  /** [2026-11-19] new / changed picks files -> tabs; returns the names of the tabs made */
  syncPicks: () => Promise<string[]>;
  /** [2026-11-23] bot r004 -> watchlist tab of its trading day (first); names of the tabs made */
  syncR004: () => Promise<string[]>;
  /** [2026-12-07] today's rebound alert symbols -> the ALARM tab */
  syncAlarm: () => Promise<void>;
  /** add / remove a code in a group */
  toggleWatch: (groupId: string, code: string) => void;
  theme: Theme;
  setTheme: (t: Theme) => void;
  /** [2026-11-20] 글자 크기, points (8 - 14, default 10) */
  fontPt: number;
  setFontPt: (pt: number) => void;
  /** [2026-11-20] the open symbol windows (chart / current price / info / news) show `code`; nothing is opened */
  followCode: (code: string) => void;
  /** [2026-12-12] #8 custom workspace layout presets */
  customPresets: LayoutPreset[];
  applyPreset: (preset: LayoutPreset) => void;
  savePreset: (name: string) => boolean;
  deletePreset: (id: string) => void;
}

const LAYOUT_KEY = 'htsh.layout.v1';
let seq = 1;
const newId = () => `w${Date.now().toString(36)}${seq++}`;

/** [2026-11-20] one window per kind: the front one (highest z) of each kind is kept */
export function onePerKind(wins: Win[]): Win[] {
  const best = new Map<string, Win>();
  for (const w of wins) {
    const b = best.get(w.type);
    if (!b || (w.z || 0) > (b.z || 0)) best.set(w.type, w);
  }
  return wins.filter((w) => best.get(w.type) === w);
}

function loadLayout(): { wins: Win[]; lastCode: string } {
  try {
    const v = JSON.parse(localStorage.getItem(LAYOUT_KEY) || 'null');
    if (v && Array.isArray(v.wins)) return { wins: onePerKind(v.wins.filter((w: Win) => w && WIN_TITLE[w.type])), lastCode: v.lastCode || '005930' };
  } catch {
    /* storage unavailable */
  }
  return { wins: [], lastCode: '005930' };
}

let saveTimer: ReturnType<typeof setTimeout> | null = null;
function saveLayout(s: { wins: Win[]; lastCode: string }) {
  if (saveTimer) clearTimeout(saveTimer);
  saveTimer = setTimeout(() => {
    try {
      localStorage.setItem(LAYOUT_KEY, JSON.stringify({ wins: s.wins, lastCode: s.lastCode }));
    } catch {
      /* storage unavailable */
    }
  }, 400);
}

const clampWin = (w: Win, a: Area): Win => {
  const ww = Math.max(260, Math.min(w.w, a.w));
  const hh = Math.max(160, Math.min(w.h, a.h));
  return { ...w, w: ww, h: hh, x: Math.max(0, Math.min(w.x, a.w - 80)), y: Math.max(0, Math.min(w.y, a.h - 32)) };
};
/** [2026-12-02] the frame as drawn: the saved place / size kept inside the work area (the saved values are not changed) */
export const displayedWin = (w: Win, a: Area): Win => (a.w > 0 && a.h > 0 ? clampWin(w, a) : w);

const initial = loadLayout();

const WATCH_KEY = 'htsh.watch.v1';
const PRESETS_KEY = 'htsh.layout.presets.v1';
const THEME_KEY = 'htsh.theme';
const FONT_KEY = 'autobothtsh.fontPt';
export const FONT_PTS = [8, 9, 10, 11, 12, 13, 14];
export const FONT_PT_DEFAULT = 9;
export function loadFontPt(): number {
  try {
    const v = Number(localStorage.getItem(FONT_KEY));
    if (FONT_PTS.includes(v)) return v;
  } catch {
    /* storage unavailable */
  }
  return FONT_PT_DEFAULT;
}
/** the app's text size variable (styles.css --fs) */
export function applyFontPt(pt: number): void {
  document.documentElement.style.setProperty('--fs', `${pt}pt`);
}
export const DEFAULT_WATCH = ['005930', '000660', '035420', '035720', '005380', '051910', '068270', '105560'];
export const newGroupId = () => `g${Date.now().toString(36)}${seq++}`;

function loadWatch(): WatchGroup[] {
  try {
    const v = JSON.parse(localStorage.getItem(WATCH_KEY) || 'null');
    if (Array.isArray(v) && v.length) return v.filter((g) => g && g.id && Array.isArray(g.codes));
  } catch {
    /* storage unavailable */
  }
  // first run: an older watchlist window's codes become the first group
  const old = initial.wins.find((w) => w.type === 'watch' && Array.isArray(w.opts.codes))?.opts.codes as string[] | undefined;
  return [{ id: 'g1', name: '관심 1', codes: old?.length ? old : DEFAULT_WATCH }];
}
/** the watchlist file was read: from now on every change is written to it */
let watchFileReady = false;
function saveWatch(g: WatchGroup[], imported: Record<string, number | string>) {
  try {
    localStorage.setItem(WATCH_KEY, JSON.stringify(g));
  } catch {
    /* storage unavailable */
  }
  if (watchFileReady) void window.hts.watchSave({ groups: g, imported }).catch(() => undefined);
}

function loadTheme(): Theme {
  try {
    const t = localStorage.getItem(THEME_KEY);
    if (t === 'light' || t === 'dark') return t;
  } catch {
    /* storage unavailable */
  }
  return 'system';
}
export function applyTheme(t: Theme): void {
  if (t === 'system') delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = t;
}

function loadCustomPresets(): LayoutPreset[] {
  try {
    return normalizeCustomPresets(JSON.parse(localStorage.getItem(PRESETS_KEY) || 'null'));
  } catch {
    return [];
  }
}

function persistCustomPresets(list: LayoutPreset[]): void {
  try {
    localStorage.setItem(PRESETS_KEY, JSON.stringify(list));
  } catch {
    /* storage unavailable */
  }
}

export const useStore = create<State>()((set, get) => {
  const commit = (patch: Partial<State>) => {
    set(patch);
    const s = get();
    saveLayout({ wins: s.wins, lastCode: s.lastCode });
  };
  const upd = (id: string, f: (w: Win) => Win) => commit({ wins: get().wins.map((w) => (w.id === id ? f(w) : w)) });

  return {
    auth: null,
    wins: initial.wins,
    active: initial.wins.length ? initial.wins.reduce((a, w) => (w.z > a.z ? w : a)).id : null,
    zTop: Math.max(1, ...initial.wins.map((w) => w.z)),
    area: { w: 1200, h: 800 },
    rt: { quotes: {}, books: {}, trades: {}, tradeDay: {} },
    lastCode: initial.lastCode,

    setAuth: (auth) => set({ auth }),
    // [2026-12-02] (user 2026-12-02: a resized window came back smaller after a restart) the work area is smaller for a moment while
    // the app starts (or when the app window is made smaller): the saved size / place is no longer cut to it - the frame is drawn
    // inside the area (Workspace displayedWin) and the saved values stay
    setArea: (area) => set({ area }),

    open: (type, init) => {
      const s = get();
      // [2026-11-20] one window per kind: bring the open one to the front
      const had = s.wins.find((x) => x.type === type);
      if (had) {
        s.focus(had.id);
        if (init?.code && SYMBOL_WINS.includes(type) && had.code !== init.code) get().setCode(had.id, init.code);
        return had.id;
      }
      const [w, h] = DEFAULT_SIZE[type];
      const n = s.wins.filter((x) => !x.min).length;
      const x = Math.min(24 + (n % 8) * 28, Math.max(0, s.area.w - w));
      const y = Math.min(16 + (n % 8) * 28, Math.max(0, s.area.h - h));
      const id = newId();
      const z = s.zTop + 1;
      const win = clampWin({ id, type, x, y, w, h, z, min: false, max: false, link: init?.link ?? (SYMBOL_WINS.includes(type) ? 1 : 0), code: init?.code || s.lastCode, opts: init?.opts || {} }, s.area);
      commit({ wins: [...s.wins, win], active: id, zTop: z });
      return id;
    },
    openOrder: (code, side, price) => {
      const id = get().open('order', { code });
      get().setOpts(id, { side, price: price || 0, at: Date.now(), pcode: code });
      return id;
    },
    openBot: (tab) => {
      const s = get();
      const w = s.wins.find((x) => x.type === botWinOf(tab));
      if (w) {
        s.focus(w.id);
        return w.id;
      }
      return s.open(botWinOf(tab));
    },
    close: (id) => {
      const wins = get().wins.filter((w) => w.id !== id);
      commit({ wins, active: wins.length ? wins.reduce((a, w) => (w.z > a.z ? w : a)).id : null });
    },
    focus: (id) => {
      const s = get();
      if (s.active === id && s.wins.find((w) => w.id === id)?.z === s.zTop) return;
      const z = s.zTop + 1;
      commit({ wins: s.wins.map((w) => (w.id === id ? { ...w, z, min: false } : w)), active: id, zTop: z });
    },
    move: (id, x, y) => upd(id, (w) => clampWin({ ...w, x: Math.round(x), y: Math.round(y), max: false }, get().area)),
    resize: (id, w, h, x, y) => upd(id, (v) => clampWin({ ...v, w: Math.round(w), h: Math.round(h), x: Math.round(x ?? v.x), y: Math.round(y ?? v.y), max: false }, get().area)),
    toggleMin: (id) => {
      const s = get();
      const w = s.wins.find((x) => x.id === id);
      if (!w) return;
      if (w.min) get().focus(id);
      else commit({ wins: s.wins.map((x) => (x.id === id ? { ...x, min: true } : x)), active: s.active === id ? null : s.active });
    },
    toggleMax: (id) => upd(id, (w) => ({ ...w, max: !w.max, min: false })),
    setCode: (id, code) => {
      rememberSymbol(code); // [2026-11-26] symbol input history
      const s = get();
      const src = id ? s.wins.find((w) => w.id === id) : null;
      const wins = s.wins.map((w) => {
        if (!SYMBOL_WINS.includes(w.type)) return w;
        if (w.id === id) return { ...w, code };
        if (src && src.link && w.link === src.link) return { ...w, code };
        return w;
      });
      commit({ wins, lastCode: code });
    },
    setLink: (id, link) => upd(id, (w) => ({ ...w, link })),
    setOpts: (id, patch) => upd(id, (w) => ({ ...w, opts: { ...w.opts, ...patch } })),

    arrange: (mode) => {
      const s = get();
      const vis = s.wins.filter((w) => !w.min).sort((a, b) => a.z - b.z);
      const n = vis.length;
      if (!n) return;
      const { w: AW, h: AH } = s.area;
      const pos = new Map<string, Partial<Win>>();
      if (mode === 'cascade') {
        const ww = Math.round(AW * 0.62);
        const hh = Math.round(AH * 0.66);
        vis.forEach((w, i) => pos.set(w.id, { x: (i * 30) % Math.max(30, AW - ww), y: (i * 30) % Math.max(30, AH - hh), w: ww, h: hh }));
      } else if (mode === 'rows' || mode === 'cols') {
        vis.forEach((w, i) =>
          pos.set(
            w.id,
            mode === 'rows'
              ? { x: 0, y: Math.round((AH / n) * i), w: AW, h: Math.round(AH / n) }
              : { x: Math.round((AW / n) * i), y: 0, w: Math.round(AW / n), h: AH },
          ),
        );
      } else {
        const cols = Math.ceil(Math.sqrt(n));
        const rows = Math.ceil(n / cols);
        vis.forEach((w, i) => {
          const r = Math.floor(i / cols);
          const inRow = r === rows - 1 ? n - cols * (rows - 1) : cols;
          const c = i - r * cols;
          const cw = AW / inRow;
          pos.set(w.id, { x: Math.round(c * cw), y: Math.round((AH / rows) * r), w: Math.round(cw), h: Math.round(AH / rows) });
        });
      }
      let z = s.zTop;
      commit({ wins: s.wins.map((w) => (pos.has(w.id) ? { ...w, ...pos.get(w.id), max: false, z: ++z } : w)), zTop: z });
    },
    minimizeAll: () => commit({ wins: get().wins.map((w) => ({ ...w, min: true })), active: null }),
    restoreAll: () => commit({ wins: get().wins.map((w) => ({ ...w, min: false, max: false })) }),
    closeAll: () => commit({ wins: [], active: null }),

    applyRt: (batch) => {
      const rt = get().rt;
      const quotes = { ...rt.quotes };
      const books = { ...rt.books };
      const trades = { ...rt.trades };
      const tradeDay = { ...rt.tradeDay };
      const now = Date.now();
      const day = kstDay();
      const newTrades = new Map<string, TradeTick[]>();
      for (const d of batch) {
        if (d.tr === 'H0STCNT0') {
          const { trade, quote } = wsToTrade(d.rec);
          quotes[d.code] = { ...quotes[d.code], ...Object.fromEntries(Object.entries(quote).filter(([, v]) => v !== undefined && !(typeof v === 'number' && Number.isNaN(v)))), at: now };
          newTrades.set(d.code, [...(newTrades.get(d.code) || []), trade]);
        } else if (d.tr === 'H0STASP0') {
          books[d.code] = { ...wsToOrderBook(d.rec), at: now };
        }
      }
      // one merge per code and batch (the cache can hold 30,000 trades)
      for (const [code, list] of newTrades) {
        const base = tradeDay[code] === day ? trades[code] || [] : [];
        tradeDay[code] = day;
        trades[code] = addRealtimeTrades(base, list);
      }
      set({ rt: { quotes, books, trades, tradeDay } });
    },
    mergeTrades: (code, list) => {
      const rt = get().rt;
      const day = kstDay();
      const cur = rt.tradeDay[code] === day ? rt.trades[code] || [] : [];
      const next = mergeTrades(cur, list);
      if (next !== cur || rt.tradeDay[code] !== day) set({ rt: { ...rt, trades: { ...rt.trades, [code]: next }, tradeDay: { ...rt.tradeDay, [code]: day } } });
    },
    resetLayout: () => {
      try {
        localStorage.removeItem(LAYOUT_KEY);
      } catch {
        /* storage unavailable */
      }
      commit({ wins: [], active: null });
    },

    followCode: (code) => {
      const s = get();
      // [2026-11-29] the toolbar's symbol box follows too, also when no symbol window is open
      if (!s.wins.some((w) => SYMBOL_WINS.includes(w.type) && w.code !== code)) return void (s.lastCode !== code && commit({ lastCode: code }));
      commit({ wins: s.wins.map((w) => (SYMBOL_WINS.includes(w.type) ? { ...w, code } : w)), lastCode: code });
    },
    setCodeAll: (code) => {
      rememberSymbol(code);
      const s = get();
      if (!s.wins.some((w) => SYMBOL_WINS.includes(w.type))) {
        commit({ lastCode: code });
        get().open('chart', { code });
        return;
      }
      commit({ wins: s.wins.map((w) => (SYMBOL_WINS.includes(w.type) ? { ...w, code } : w)), lastCode: code });
    },
    watch: loadWatch(),
    setWatch: (groups) => {
      const prev = get().watch;
      set({ watch: groups });
      saveWatch(groups, get().watchImported);
      // [2026-11-30] (user 2026-11-30) a symbol added to / removed from the Select / EdgeAI / VWAP tab is stored as that trading
      // method's "항상 포함" / "항상 제외" on the bot (r016 targets config) - after a confirmation; effective from the next
      // composition (구성 적용 / the post-close job) and an r003 restart
      const edits = selectionEdits(prev, groups);
      if (edits.length)
        void saveSelectionEdits(edits).then((bad) => {
          // [2026-12-01 Codex review] a change the bot did not store is undone in the tab (only when the tab still shows that change)
          if (!bad.length) return;
          const cur = get().watch;
          const back = undoSelectionEdits(cur, bad);
          if (back.some((g, i) => g !== cur[i])) {
            set({ watch: back });
            saveWatch(back, get().watchImported);
          }
        });
    },
    watchImported: {},
    initWatch: async () => {
      if (watchFileReady) return;
      const f = await window.hts.watchLoad().catch(() => null);
      watchFileReady = true;
      if (f && f.groups.length) {
        const rn = renamePickTabs(f.groups);
        set({ watch: rn.groups, watchImported: f.imported || {} });
        if (rn.changed) saveWatch(rn.groups, f.imported || {});
        try {
          localStorage.setItem(WATCH_KEY, JSON.stringify(rn.groups));
        } catch {
          /* storage unavailable */
        }
      } else saveWatch(get().watch, get().watchImported); // first start: the localStorage groups move into the file
      await get().syncPicks();
    },
    syncPicks: async () => {
      if (!watchFileReady) return [];
      const picks = await window.hts.watchPicks().catch(() => []);
      const r = mergePicks(get().watch, get().watchImported, picks, newGroupId, WATCH_MAX);
      if (!r.changed) return [];
      set({ watch: r.groups, watchImported: r.imported });
      saveWatch(r.groups, r.imported);
      return r.added;
    },
    syncR004: async () => {
      if (!watchFileReady || !window.api?.watchlistGet) return [];
      const res = await window.api.watchlistGet().catch(() => null);
      if (!res?.ok) return [];
      const e = r004Entry(res.data);
      // [2026-11-30] + the Select / EdgeAI / VWAP tabs of the scan; new tabs go to the front one by one, so the list is given in
      // reverse: the result reads date tab, Select, EdgeAI, VWAP
      // [2026-12-14] (Codex 41st re-review) the selection tabs (SWING) are merged also when r004 gives no date tab
      const sel = selectionEntries(res.data?.selection);
      const picks = e ? [...sel.reverse(), e] : sel.reverse();
      const r = picks.length
        ? mergePicks(get().watch, get().watchImported, picks, newGroupId, WATCH_MAX, true)
        : { groups: get().watch, imported: get().watchImported, changed: false, added: [] as string[] };
      // [2026-12-21] (user: "VRM 탭 고정") the fixed VRM tab = the bot's VWAP 회복 모멘텀 list (also without a scan)
      const v0 = syncVrmTab(r.groups, r.imported, res.data?.selection?.vrm, newGroupId, WATCH_MAX);
      // [2026-12-25] (dual-basis-swing step 7) the fixed 스윙가상 tab (r042 paper swing book) + one alert a day for the 09:30 picks
      const swingOpen = res.data?.selection?.swing_open;
      const sw = syncSwingPaperTab(v0.groups, v0.imported, swingOpen && !swingOpen.book_error ? swingOpen.book : undefined, newGroupId, WATCH_MAX);
      const v = { groups: sw.groups, imported: sw.imported, changed: v0.changed || sw.changed };
      // (agy9 P1) kstDay of this module - shared/reboundReplay imports node:fs, which the renderer bundle cannot load
      const ev = swingPickAlert(swingOpen, kstDay().replace(/-/g, ''));
      if (ev) {
        let seen = '';
        try {
          seen = localStorage.getItem(SWING_ALERT_KEY) || '';
        } catch {
          /* storage unavailable */
        }
        if (seen !== ev.key) {
          try {
            localStorage.setItem(SWING_ALERT_KEY, ev.key);
          } catch {
            /* storage unavailable: the main process still dedups by key while it runs */
          }
          void window.hts.botAlertNotify?.(ev).catch(() => undefined);
        }
      }
      if (!r.changed && !v.changed) return [];
      set({ watch: v.groups, watchImported: v.imported });
      saveWatch(v.groups, v.imported);
      return r.added;
    },
    syncAlarm: async () => {
      if (!watchFileReady) return;
      const items = await window.hts.reboundHistory().catch(() => null);
      if (!items) return;
      // the latest alert first (todayAlerts lists each code's alerts newest first)
      const codes = [...todayAlerts(items, Date.now()).entries()].sort((a, b) => b[1][0].at - a[1][0].at).map(([c]) => c);
      const r = syncAlarmTab(get().watch, codes, newGroupId, WATCH_MAX);
      if (!r.changed) return;
      set({ watch: r.groups });
      saveWatch(r.groups, get().watchImported);
    },
    toggleWatch: (groupId, code) => {
      const groups = get().watch.map((g) => {
        if (g.id !== groupId) return g;
        if (g.codes.includes(code)) return { ...g, codes: g.codes.filter((c) => c !== code) };
        return g.codes.length >= WATCH_MAX ? g : { ...g, codes: [...g.codes, code] };
      });
      get().setWatch(groups);
    },
    fontPt: loadFontPt(),
    setFontPt: (pt) => {
      const v = FONT_PTS.includes(pt) ? pt : FONT_PT_DEFAULT;
      set({ fontPt: v });
      applyFontPt(v);
      try {
        localStorage.setItem(FONT_KEY, String(v));
      } catch {
        /* storage unavailable */
      }
    },
    theme: loadTheme(),
    setTheme: (theme) => {
      set({ theme });
      applyTheme(theme);
      try {
        if (theme === 'system') localStorage.removeItem(THEME_KEY);
        else localStorage.setItem(THEME_KEY, theme);
      } catch {
        /* storage unavailable */
      }
    },
    customPresets: loadCustomPresets(),
    applyPreset: (preset) => {
      const s = get();
      let z = s.zTop;
      const wins: Win[] = [];
      for (const pw of preset.wins) {
        const type = pw.type as WinType;
        if (!WIN_TITLE[type]) continue;
        const w = clampWin(
          {
            id: newId(),
            type,
            x: pw.x,
            y: pw.y,
            w: pw.w,
            h: pw.h,
            z: ++z,
            min: !!pw.min,
            max: !!pw.max,
            link: pw.link ?? 0,
            code: s.lastCode,
            opts: {},
          },
          s.area,
        );
        wins.push(w);
      }
      const nextWins = onePerKind(wins);
      commit({ wins: nextWins, active: nextWins.length ? nextWins[nextWins.length - 1].id : null, zTop: z });
    },
    savePreset: (name) => {
      const trimmed = String(name || '').trim().slice(0, 32);
      const curWins = get().wins;
      if (!trimmed || !curWins.length) return false;
      const preset: LayoutPreset = {
        id: `p${Date.now().toString(36)}`,
        name: trimmed,
        wins: curWins.map((w) => ({
          type: w.type,
          x: w.x,
          y: w.y,
          w: w.w,
          h: w.h,
          ...(w.link ? { link: w.link } : {}),
          ...(w.min ? { min: true } : {}),
          ...(w.max ? { max: true } : {}),
        })),
      };
      const next = [preset, ...get().customPresets.filter((p) => p.name !== trimmed)].slice(0, PRESET_MAX);
      set({ customPresets: next });
      persistCustomPresets(next);
      return true;
    },
    deletePreset: (id) => {
      const next = get().customPresets.filter((p) => p.id !== id);
      set({ customPresets: next });
      persistCustomPresets(next);
    },
  };
});

export function initStore(): void {
  applyTheme(useStore.getState().theme);
  // [2026-11-20] 글자 크기 (points): saved size, Ctrl + = / Ctrl + - / Ctrl + 0 (= 9pt); the old zoom setting is reset to 100 %
  window.hts.setZoom(1);
  applyFontPt(useStore.getState().fontPt);
  window.addEventListener('keydown', (e) => {
    if (!e.ctrlKey || e.altKey || e.metaKey) return;
    const s = useStore.getState();
    const i = Math.max(0, FONT_PTS.indexOf(s.fontPt));
    if (e.key === '=' || e.key === '+') s.setFontPt(FONT_PTS[Math.min(FONT_PTS.length - 1, i + 1)]);
    else if (e.key === '-') s.setFontPt(FONT_PTS[Math.max(0, i - 1)]);
    else if (e.key === '0') s.setFontPt(FONT_PT_DEFAULT);
    else return;
    e.preventDefault();
  });
  void window.hts.authState().then((a) => useStore.getState().setAuth(a));
  window.hts.onAuth((a) => useStore.getState().setAuth(a));
  window.hts.onRtStatus((rt) => {
    const a = useStore.getState().auth;
    if (a) useStore.getState().setAuth({ ...a, rt });
  });
  window.hts.onRt((batch) => useStore.getState().applyRt(batch));
  // screen-test hook: change the displayed realtime state (UI only, nothing is sent to KIS)
  (window as unknown as { __htsTest: unknown }).__htsTest = {
    setRt: (status: 'off' | 'connecting' | 'on' | 'error') => {
      const a = useStore.getState().auth;
      if (a) useStore.getState().setAuth({ ...a, rt: { status } });
    },
  };
}
