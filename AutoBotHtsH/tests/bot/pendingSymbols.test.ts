/*
 * Update log
 * - [2026-12-28] type=test - before r003 starts (no symbol in the day's log) the symbol lists offer the methods' targets
 */
import { describe, expect, it } from 'vitest';
import { pendingSymbols } from '../../src/bot/renderer/src/pendingSymbols';
import type { SymbolSummary } from '../../src/bot/shared/types';

const t = (effective: string[], running: string[] | null = null) => ({ effective, running, pending: false });
const targets = { rule: t(['066570', '003550']), vrm: t(['066570', '006340']) };

describe('target symbols before the bot starts', () => {
  it('lists the union of the targets with the known names', () => {
    expect(pendingSymbols([], targets, false, { '066570': 'LG전자' })).toEqual([
      { code: '003550', name: '' },
      { code: '006340', name: '' },
      { code: '066570', name: 'LG전자' },
    ]);
  });
  it('steps aside once the log names a symbol, or before the snapshot is read', () => {
    expect(pendingSymbols([{ code: '066570' } as SymbolSummary], targets, false, {})).toEqual([]);
    expect(pendingSymbols(undefined, targets, false, {})).toEqual([]);
  });
  it('does not guess the list of a running bot that did not report it', () => {
    expect(pendingSymbols([], targets, null, {})).toEqual([]);
    expect(pendingSymbols([], { rule: t(['003550'], ['066570']) }, true, {})).toEqual([{ code: '066570', name: '' }]);
  });
});
