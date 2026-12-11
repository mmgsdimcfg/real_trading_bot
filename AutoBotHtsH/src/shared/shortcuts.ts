/*
 * Update log
 * - [2026-12-12] type=feat - Safe navigation & focus keyboard shortcuts (never binds order/cancel/emergency actions) (#10)
 */

export type ShortcutAction =
  | 'focusSearch'
  | 'win:chart'
  | 'win:quote'
  | 'win:order'
  | 'win:watch'
  | 'bot:control'
  | 'bot:positions'
  | 'bot:trades'
  | 'bot:paper';

export const SHORTCUT_LIST: { keys: string; label: string; action: ShortcutAction }[] = [
  { keys: 'Ctrl+K', label: '종목 검색', action: 'focusSearch' },
  { keys: 'Alt+1', label: '차트 창', action: 'win:chart' },
  { keys: 'Alt+2', label: '현재가 창', action: 'win:quote' },
  { keys: 'Alt+3', label: '주문 창', action: 'win:order' },
  { keys: 'Alt+4', label: '관심종목 창', action: 'win:watch' },
  { keys: 'Alt+5', label: '봇 제어', action: 'bot:control' },
  { keys: 'Alt+6', label: '봇 보유현황', action: 'bot:positions' },
  { keys: 'Alt+7', label: '봇 매매결과', action: 'bot:trades' },
  { keys: 'Alt+8', label: '봇 가상매매', action: 'bot:paper' },
];

export interface ShortcutEventLike {
  key: string;
  ctrlKey: boolean;
  altKey: boolean;
  metaKey: boolean;
  shiftKey: boolean;
  inInput: boolean;
}

export function isInputTarget(target: EventTarget | null): boolean {
  if (!target || typeof target !== 'object') return false;
  const el = target as { tagName?: string; isContentEditable?: boolean };
  const tag = String(el.tagName || '').toUpperCase();
  return !!el.isContentEditable || tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT';
}

export function matchShortcut(e: ShortcutEventLike): ShortcutAction | null {
  if (e.inInput) return null;
  const k = String(e.key || '').toLowerCase();
  if ((e.ctrlKey || e.metaKey) && !e.altKey && !e.shiftKey && k === 'k') {
    return 'focusSearch';
  }
  if (!e.ctrlKey && !e.metaKey && e.altKey && !e.shiftKey) {
    switch (k) {
      case '1':
        return 'win:chart';
      case '2':
        return 'win:quote';
      case '3':
        return 'win:order';
      case '4':
        return 'win:watch';
      case '5':
        return 'bot:control';
      case '6':
        return 'bot:positions';
      case '7':
        return 'bot:trades';
      case '8':
        return 'bot:paper';
      default:
        return null;
    }
  }
  return null;
}
