/*
 * Update log
 * - [2026-12-25] type=feat - (user 2026-12-25: 상단 메뉴바를 기능별 드롭다운으로, AutoBotH 왼쪽 메뉴 구성 참고) the groups of the main
 *   toolbar's menubar (components/Chrome.tsx MenuBar): the HTS windows in 시세 / 주문 / 관심목록 / 정보, then the AutoBotH sidebar's
 *   운영 / 매매 방식 / 분석 / 시스템 (매매 방식 = one entry per method with its mode badge), then 창 배치 (built in Chrome.tsx). The
 *   entries, the shortcut shown beside them, the mode badge and the keyboard moves are here so they are tested
 *   (tests/toolbarMenus.test.ts)
 * - [2026-12-25] type=fix - (Antigravity review agy1 P2) runEntry (what an entry opens) and menuKey (what a key does in the menubar) are
 *   here as plain functions so their routing is tested (was inline in Chrome.tsx MenuBar)
 */

import type { MethodTab } from '../../bot/renderer/src/store';
import { strategyModeKo, type StrategyModeInfo } from '../../bot/shared/strategy';
import { SHORTCUT_LIST } from '../../shared/shortcuts';
import type { BotTab, BotWinType, WinType } from './store';

/** a menu entry: an HTS window (opened on the active window's symbol, as the old "+ 차트" buttons), a bot window (opened, or brought
 *  to the front when open), the method board on one method (매매 방식 group, with its mode badge) or the rebound watcher window */
export type MenuItem =
  | { kind: 'win'; win: Exclude<WinType, BotWinType>; label: string }
  | { kind: 'bot'; tab: Exclude<BotTab, 'method'> }
  | { kind: 'method'; method: MethodTab; label: string }
  | { kind: 'rebound'; label: string };

export interface MenuGroup {
  key: string;
  label: string;
  /** the group button's tooltip */
  tip: string;
  /** an AutoBotH group (a separator before the first one, as the old 봇 ▾ menu sat apart) */
  bot?: boolean;
  items: MenuItem[];
}

const win = (w: Exclude<WinType, BotWinType>, label: string): MenuItem => ({ kind: 'win', win: w, label });
const bot = (tab: Exclude<BotTab, 'method'>): MenuItem => ({ kind: 'bot', tab });
const method = (m: MethodTab, label: string): MenuItem => ({ kind: 'method', method: m, label });

/** the menubar groups in their order; 창 배치 (arrange / layout presets) follows them (Chrome.tsx).
 *  관심목록 / 정보 keep the user's 2026-12-05 menus; the bot groups are the AutoBotH sidebar's (labels of the bot windows = BOT_TITLE) */
export const MENU_GROUPS: MenuGroup[] = [
  { key: 'quote', label: '시세', tip: '차트 · 차트+지수 · 현재가 창 열기 (활성 창의 종목)', items: [win('chart', '차트'), win('chartIndex', '차트+지수'), win('quote', '현재가')] },
  { key: 'order', label: '주문', tip: '주문 · 잔고 창 열기', items: [win('order', '주문'), win('balance', '잔고')] },
  { key: 'watch', label: '관심목록', tip: '관심목록 창 열기 - 리스트 · 타일 · 요약', items: [win('watch', '리스트'), win('watchtile', '타일'), win('watchsum', '요약')] },
  { key: 'info', label: '정보', tip: '종목정보 · 순위 · 지수 · 뉴스 창 열기', items: [win('info', '종목정보'), win('rank', '순위'), win('index', '지수'), win('news', '뉴스')] },
  { key: 'ops', label: '운영', tip: 'AutoBotH 창 - 봇 제어 · 데이터 작업 · 수집기', bot: true, items: [bot('control'), bot('jobs'), bot('collector')] },
  {
    key: 'method',
    label: '매매 방식',
    tip: 'AutoBotH 매매 방식 현황 - 방식마다 지금 상태 (실제 / 가상 / OFF)',
    bot: true,
    items: [method('all', '전체 현황'), method('rule', '규칙 매매'), method('edge', 'Edge AI 매매'), method('vwap', 'VWAP 매매'), method('vrm', 'VRM 매매')],
  },
  {
    key: 'analysis',
    label: '분석',
    tip: 'AutoBotH 창 - 종목 보드 · 파이프라인 · 타임라인 · 봇 차트 · 보유 현황 · 매매 결과 · 가상 매매',
    bot: true,
    items: [bot('board'), bot('pipeline'), bot('timeline'), bot('chart'), bot('positions'), bot('trades'), bot('paper')],
  },
  { key: 'system', label: '시스템', tip: 'AutoBotH 설정·연결 · 반등 감시', bot: true, items: [bot('settings'), { kind: 'rebound', label: '반등감시' }] },
];

const SHORTCUT_KEYS = new Map<string, string>(SHORTCUT_LIST.map((s) => [s.action, s.keys]));
/** the keyboard shortcut that opens the same window (App.tsx runs it with the same open / openBot), '' = none */
export function shortcutOf(it: MenuItem): string {
  const act = it.kind === 'win' ? `win:${it.win}` : it.kind === 'bot' ? `bot:${it.tab}` : '';
  return SHORTCUT_KEYS.get(act) ?? '';
}

export type BadgeTone = 'live' | 'paper' | 'off';
/** the mode badge of a rule / Edge AI / VWAP entry, the AutoBotH sidebar's text (실제 / 가상 / 실제+가상 / OFF / 확인 안 됨 ...); a side
 *  that is not known keeps the neutral color with its '확인 안 됨' */
export function modeBadge(m: StrategyModeInfo): [string, BadgeTone] {
  const text = strategyModeKo(m).replace(' 매매', '');
  if (m.live === null || m.paper === null) return [text, 'off'];
  return [text, m.live ? 'live' : m.paper ? 'paper' : 'off'];
}

/** an open menu's next focused entry for ArrowDown / ArrowUp / Home / End (wrapping; i = -1: nothing focused yet), null = not a move */
export function menuMove(i: number, n: number, key: string): number | null {
  if (n <= 0) return null;
  if (key === 'ArrowDown') return i < 0 ? 0 : (i + 1) % n;
  if (key === 'ArrowUp') return i < 0 ? n - 1 : (i - 1 + n) % n;
  if (key === 'Home') return 0;
  if (key === 'End') return n - 1;
  return null;
}

/** the group beside group i for ArrowLeft / ArrowRight (wrapping), null = not a move */
export function groupMove(i: number, n: number, key: string): number | null {
  if (n <= 0 || i < 0) return null;
  if (key === 'ArrowRight') return (i + 1) % n;
  if (key === 'ArrowLeft') return (i - 1 + n) % n;
  return null;
}

/** the store calls an entry needs (Chrome.tsx passes the workspace store's open / openBot and the bot store's openMethod) */
export interface MenuDeps {
  open: (w: Exclude<WinType, BotWinType>, opts: { code: string }) => unknown;
  openBot: (tab: Exclude<BotTab, 'method'>) => unknown;
  openMethod: (m: MethodTab) => unknown;
  /** the rebound window, through its 'rebound-settings' event as the old 반등감시 button */
  rebound: () => unknown;
}
/** what an entry does: an HTS window on `code` (the active window's symbol, else the last one - the old "+ 차트" buttons), a bot
 *  window opened or brought to the front, the method board on that method, the rebound window */
export function runEntry(it: MenuItem, code: string, d: MenuDeps): void {
  if (it.kind === 'win') d.open(it.win, { code });
  else if (it.kind === 'bot') d.openBot(it.tab);
  else if (it.kind === 'method') d.openMethod(it.method);
  else d.rebound();
}

/** where a key was pressed in the menubar: the open group (null = none), the group button it was on, inside an open menu, in a text
 *  field (the preset name), and the focused entry of the open menu (-1 = none) out of `entries` */
export interface MenuKeyAt {
  menu: string | null;
  button?: string;
  inMenu: boolean;
  inInput: boolean;
  entry: number;
  entries: number;
}
export type MenuKeyAct =
  /** Esc: close the open menu and focus its group button */
  | { act: 'close'; focus: string }
  /** open a group's menu and focus its first / last entry once it shows */
  | { act: 'open'; key: string; focus: 'first' | 'last' }
  /** focus a group button; open: its menu replaces the open one */
  | { act: 'button'; key: string; open: boolean }
  /** focus the first / last entry of the open menu */
  | { act: 'entry'; which: 'first' | 'last' }
  /** focus entry `to` of the open menu */
  | { act: 'move'; to: number };
/** [2026-12-25] what a key does in the menubar (keys = the group keys in their order), null = nothing (the key goes on as usual):
 *  Esc closes back to the group button (also in the preset name field); a text field keeps every other key; ← → go to the group
 *  beside (on its first entry when pressed in a menu, else to its button - its menu replacing an open one); ↓ / ↑ on a group button
 *  open it on its first / last entry; ↑ ↓ Home End move in the open menu */
export function menuKey(key: string, at: MenuKeyAt, keys: string[]): MenuKeyAct | null {
  if (key === 'Escape') return at.menu ? { act: 'close', focus: at.menu } : null;
  if (at.inInput || (!at.button && !at.inMenu)) return null;
  const side = groupMove(keys.indexOf(at.button ?? at.menu ?? ''), keys.length, key);
  if (side !== null) return at.inMenu ? { act: 'open', key: keys[side], focus: 'first' } : { act: 'button', key: keys[side], open: at.menu !== null };
  if (at.button && (key === 'ArrowDown' || key === 'ArrowUp')) {
    const which = key === 'ArrowDown' ? 'first' : 'last';
    return at.menu === at.button ? { act: 'entry', which } : { act: 'open', key: at.button, focus: which };
  }
  if (!at.inMenu) return null;
  const to = menuMove(at.entry, at.entries, key);
  return to === null ? null : { act: 'move', to };
}
