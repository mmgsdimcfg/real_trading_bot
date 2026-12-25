/*
 * Update log
 * - [2026-12-25] type=test - (user 2026-12-25: 상단 메뉴바를 기능별 드롭다운으로) the menubar groups keep every window the old toolbar
 *   opened, the bot groups follow the AutoBotH sidebar, each Alt shortcut sits beside its window's entry, the 매매 방식 mode badges, and
 *   the keyboard moves of an open menu
 * - [2026-12-25] type=test - (Antigravity review agy1 P2) dry-run without orders badge, runEntry routing, menuKey (every key path of
 *   the menubar: Esc, text field, ← → on a button / in a menu, ↓ ↑ on a button, moves in a menu)
 */

import { describe, expect, it, vi } from 'vitest';

// minimal browser globals for the renderer store (BOT_TABS)
const kv = new Map<string, string>();
vi.stubGlobal('localStorage', { getItem: (k: string) => kv.get(k) ?? null, setItem: (k: string, v: string) => kv.set(k, v), removeItem: (k: string) => kv.delete(k) });
vi.stubGlobal('window', { addEventListener: () => {}, removeEventListener: () => {}, dispatchEvent: () => true });

const { BOT_TABS } = await import('../src/renderer/src/store');
const { MENU_GROUPS, groupMove, menuKey, menuMove, modeBadge, runEntry, shortcutOf } = await import('../src/renderer/src/toolbarMenus');
const { SHORTCUT_LIST } = await import('../src/shared/shortcuts');

const items = MENU_GROUPS.flatMap((g) => g.items);

describe('toolbar menubar groups', () => {
  it('keeps every window the old toolbar opened, each once', () => {
    // old: + 차트 / + 차트+지수 / + 현재가 / + 주문 / + 잔고, 관심목록 ▾, 정보 ▾
    const OLD_WINS = ['chart', 'chartIndex', 'quote', 'order', 'balance', 'watch', 'watchtile', 'watchsum', 'info', 'rank', 'index', 'news'];
    const wins = items.flatMap((it) => (it.kind === 'win' ? [it.win] : []));
    expect([...wins].sort()).toEqual([...OLD_WINS].sort());
    // old 봇 ▾: every bot tab (매매 방식 현황 now through its method entries)
    const bots = items.flatMap((it) => (it.kind === 'bot' ? [it.tab] : []));
    expect([...bots, 'method'].sort()).toEqual([...BOT_TABS].sort());
    expect(items.filter((it) => it.kind === 'method').map((it) => (it.kind === 'method' ? it.method : ''))).toEqual(['all', 'rule', 'edge', 'vwap', 'vrm']);
    // old 반등감시 button
    expect(items.filter((it) => it.kind === 'rebound')).toHaveLength(1);
  });

  it('puts the HTS groups first, then the AutoBotH sidebar groups in its order', () => {
    expect(MENU_GROUPS.map((g) => g.label)).toEqual(['시세', '주문', '관심목록', '정보', '운영', '매매 방식', '분석', '시스템']);
    expect(MENU_GROUPS.filter((g) => g.bot).map((g) => g.label)).toEqual(['운영', '매매 방식', '분석', '시스템']);
    const tabsOf = (key: string) => MENU_GROUPS.find((g) => g.key === key)!.items.flatMap((it) => (it.kind === 'bot' ? [it.tab] : []));
    expect(tabsOf('ops')).toEqual(['control', 'jobs', 'collector']);
    expect(tabsOf('analysis')).toEqual(['board', 'pipeline', 'timeline', 'chart', 'positions', 'trades', 'paper']);
    expect(tabsOf('system')).toEqual(['settings']);
    expect(new Set(MENU_GROUPS.map((g) => g.key)).size).toBe(MENU_GROUPS.length);
  });

  it('shows each Alt shortcut beside the one entry it opens', () => {
    for (const s of SHORTCUT_LIST.filter((x) => x.action !== 'focusSearch')) {
      expect(items.filter((it) => shortcutOf(it) === s.keys), s.keys).toHaveLength(1);
    }
    expect(shortcutOf({ kind: 'win', win: 'chart', label: '차트' })).toBe('Alt+1');
    expect(shortcutOf({ kind: 'bot', tab: 'paper' })).toBe('Alt+8');
    expect(shortcutOf({ kind: 'win', win: 'news', label: '뉴스' })).toBe('');
    expect(shortcutOf({ kind: 'method', method: 'rule', label: '규칙 매매' })).toBe('');
  });
});

describe('매매 방식 mode badge', () => {
  const info = (live: boolean | null, paper: boolean | null, dryRun?: boolean) => ({ live, paper, pending: false, fromRunning: false, ...(dryRun ? { dryRun } : {}) });
  it('reads as the AutoBotH sidebar', () => {
    expect(modeBadge(info(true, false))).toEqual(['실제', 'live']);
    expect(modeBadge(info(false, true))).toEqual(['가상', 'paper']);
    expect(modeBadge(info(true, true))).toEqual(['실제+가상', 'live']);
    expect(modeBadge(info(false, false))).toEqual(['OFF', 'off']);
    expect(modeBadge(info(false, true, true))).toEqual(['가상 (dry-run)', 'paper']);
    expect(modeBadge(info(false, false, true))).toEqual(['주문 안 함 (dry-run)', 'off']);
  });
  it('a side that is not known: 확인 안 됨 in the neutral color', () => {
    expect(modeBadge(info(null, null))).toEqual(['확인 안 됨', 'off']);
    expect(modeBadge(info(null, true))).toEqual(['확인 안 됨', 'off']);
    expect(modeBadge(info(true, null))).toEqual(['확인 안 됨', 'off']);
  });
});

describe('menu keyboard moves', () => {
  it('moves in an open menu, wrapping', () => {
    expect(menuMove(-1, 4, 'ArrowDown')).toBe(0);
    expect(menuMove(-1, 4, 'ArrowUp')).toBe(3);
    expect(menuMove(1, 4, 'ArrowDown')).toBe(2);
    expect(menuMove(3, 4, 'ArrowDown')).toBe(0);
    expect(menuMove(0, 4, 'ArrowUp')).toBe(3);
    expect(menuMove(2, 4, 'Home')).toBe(0);
    expect(menuMove(1, 4, 'End')).toBe(3);
    expect(menuMove(1, 4, 'Enter')).toBeNull();
    expect(menuMove(0, 0, 'ArrowDown')).toBeNull();
  });
  it('goes to the group beside, wrapping', () => {
    expect(groupMove(0, 9, 'ArrowRight')).toBe(1);
    expect(groupMove(8, 9, 'ArrowRight')).toBe(0);
    expect(groupMove(0, 9, 'ArrowLeft')).toBe(8);
    expect(groupMove(-1, 9, 'ArrowRight')).toBeNull();
    expect(groupMove(3, 9, 'ArrowDown')).toBeNull();
  });
});

describe('menu entry routing (runEntry)', () => {
  const deps = () => ({ open: vi.fn(), openBot: vi.fn(), openMethod: vi.fn(), rebound: vi.fn() });
  it('opens each kind the way the old toolbar did', () => {
    const d = deps();
    runEntry({ kind: 'win', win: 'quote', label: '현재가' }, '005930', d);
    expect(d.open).toHaveBeenCalledWith('quote', { code: '005930' });
    runEntry({ kind: 'bot', tab: 'timeline' }, '005930', d);
    expect(d.openBot).toHaveBeenCalledWith('timeline');
    runEntry({ kind: 'method', method: 'vrm', label: 'VRM 매매' }, '005930', d);
    expect(d.openMethod).toHaveBeenCalledWith('vrm');
    runEntry({ kind: 'rebound', label: '반등감시' }, '005930', d);
    expect(d.rebound).toHaveBeenCalledTimes(1);
    expect([d.open, d.openBot, d.openMethod].map((f) => f.mock.calls.length)).toEqual([1, 1, 1]);
  });
  it('every entry of every group goes to exactly one store call', () => {
    for (const it of MENU_GROUPS.flatMap((g) => g.items)) {
      const d = deps();
      runEntry(it, '000660', d);
      expect(Object.values(d).reduce((n, f) => n + f.mock.calls.length, 0)).toBe(1);
    }
  });
});

describe('menubar keys (menuKey)', () => {
  const keys = [...MENU_GROUPS.map((g) => g.key), 'arrange'];
  const at = (p: Partial<Parameters<typeof menuKey>[1]>) => ({ menu: null, inMenu: false, inInput: false, entry: -1, entries: 0, ...p });
  it('Esc closes back to the open group button, also in the preset name field', () => {
    expect(menuKey('Escape', at({ menu: 'info', inMenu: true, entry: 1, entries: 4 }), keys)).toEqual({ act: 'close', focus: 'info' });
    expect(menuKey('Escape', at({ menu: 'arrange', inMenu: true, inInput: true }), keys)).toEqual({ act: 'close', focus: 'arrange' });
    expect(menuKey('Escape', at({ button: 'info' }), keys)).toBeNull();
  });
  it('a text field and keys outside the menubar go on as usual', () => {
    for (const k of ['ArrowLeft', 'ArrowRight', 'ArrowDown', 'Home', 'End', 'Enter']) expect(menuKey(k, at({ menu: 'arrange', inMenu: true, inInput: true }), keys)).toBeNull();
    expect(menuKey('ArrowDown', at({ menu: 'quote' }), keys)).toBeNull();
    expect(menuKey('Enter', at({ button: 'quote' }), keys)).toBeNull();
    expect(menuKey('Tab', at({ menu: 'quote', inMenu: true, entry: 0, entries: 3 }), keys)).toBeNull();
  });
  it('← → on a group button: the button beside (its menu replacing an open one)', () => {
    expect(menuKey('ArrowRight', at({ button: 'quote' }), keys)).toEqual({ act: 'button', key: 'order', open: false });
    expect(menuKey('ArrowLeft', at({ button: 'quote' }), keys)).toEqual({ act: 'button', key: 'arrange', open: false });
    expect(menuKey('ArrowRight', at({ button: 'method', menu: 'method' }), keys)).toEqual({ act: 'button', key: 'analysis', open: true });
  });
  it('← → in a menu: the menu beside on its first entry', () => {
    expect(menuKey('ArrowRight', at({ menu: 'analysis', inMenu: true, entry: 3, entries: 7 }), keys)).toEqual({ act: 'open', key: 'system', focus: 'first' });
    expect(menuKey('ArrowRight', at({ menu: 'arrange', inMenu: true, entry: 0, entries: 10 }), keys)).toEqual({ act: 'open', key: 'quote', focus: 'first' });
  });
  it('↓ ↑ on a group button open it on its first / last entry, or enter the menu already open', () => {
    expect(menuKey('ArrowDown', at({ button: 'quote' }), keys)).toEqual({ act: 'open', key: 'quote', focus: 'first' });
    expect(menuKey('ArrowUp', at({ button: 'quote' }), keys)).toEqual({ act: 'open', key: 'quote', focus: 'last' });
    expect(menuKey('ArrowDown', at({ button: 'quote', menu: 'quote' }), keys)).toEqual({ act: 'entry', which: 'first' });
    expect(menuKey('ArrowUp', at({ button: 'quote', menu: 'quote' }), keys)).toEqual({ act: 'entry', which: 'last' });
    // the keys act on the focused button (the pointer moving the open menu moves the focus with it - Chrome.tsx onMouseEnter)
    expect(menuKey('ArrowDown', at({ button: 'quote', menu: 'order' }), keys)).toEqual({ act: 'open', key: 'quote', focus: 'first' });
  });
  it('↑ ↓ Home End move in the open menu, wrapping', () => {
    const m = (k: string, entry: number) => menuKey(k, at({ menu: 'analysis', inMenu: true, entry, entries: 7 }), keys);
    expect(m('ArrowDown', 2)).toEqual({ act: 'move', to: 3 });
    expect(m('ArrowDown', 6)).toEqual({ act: 'move', to: 0 });
    expect(m('ArrowUp', 0)).toEqual({ act: 'move', to: 6 });
    expect(m('Home', 4)).toEqual({ act: 'move', to: 0 });
    expect(m('End', 1)).toEqual({ act: 'move', to: 6 });
    expect(m('ArrowDown', -1)).toEqual({ act: 'move', to: 0 });
    expect(m('Enter', 2)).toBeNull();
  });
});
