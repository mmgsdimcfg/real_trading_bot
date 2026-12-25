// [2026-12-25] (user dual-basis-swing-20261225 step 7) the fixed 스윙가상 tab (r042 paper swing book) and the 09:30 swing pick alert
import { describe, expect, it } from 'vitest';
import { DEFAULT_BOT_ALERT_CONFIG, normalizeBotAlertConfig, swingPickAlert } from '../src/bot/shared/botAlerts';
import { SELECTION_METHOD, SWING_PAPER_SRC, SWING_PAPER_TAB, SWING_SRC, syncSwingPaperTab, VRM_SRC } from '../src/shared/watchPicks';

type G = { id: string; name: string; codes: string[]; src?: string };
let n = 0;
const id = () => `s${++n}`;
const B = (...codes: string[]) => codes.map((code) => ({ code }));

describe('스윙가상 tab', () => {
  const base: G[] = [
    { id: 'd', name: '12/28', codes: ['000001'], src: 'r004:20261228' },
    { id: 'w', name: 'SWING', codes: [], src: SWING_SRC },
    { id: 'v', name: 'VRM', codes: [], src: VRM_SRC },
    { id: 'u', name: 'mine', codes: ['000009'] },
  ];

  it('is not made before the first paper buy, nor for an older server', () => {
    expect(syncSwingPaperTab(base, {}, [], id, 60).changed).toBe(false);
    expect(syncSwingPaperTab(base, {}, undefined, id, 60).changed).toBe(false);
  });

  it('is made after VRM with the book order, refreshed only when the codes change', () => {
    const r = syncSwingPaperTab(base, {}, B('000050', '000040', '000040', 'bad'), id, 60);
    expect(r.changed).toBe(true);
    const at = r.groups.findIndex((g) => g.src === SWING_PAPER_SRC);
    expect(r.groups[at - 1].src).toBe(VRM_SRC);
    expect(r.groups[at]).toMatchObject({ name: SWING_PAPER_TAB, codes: ['000050', '000040'] });
    expect(syncSwingPaperTab(r.groups, r.imported, B('000050', '000040'), id, 60).changed).toBe(false);
    const r2 = syncSwingPaperTab(r.groups, r.imported, B('000060', '000050'), id, 60);
    expect(r2.groups.find((g) => g.src === SWING_PAPER_SRC)?.codes).toEqual(['000060', '000050']);
    // every position closed: the tab stays, empty
    const r3 = syncSwingPaperTab(r2.groups, r2.imported, [], id, 60);
    expect(r3.groups.find((g) => g.src === SWING_PAPER_SRC)?.codes).toEqual([]);
    // a book that could not be read (undefined) keeps the tab as it is
    expect(syncSwingPaperTab(r2.groups, r2.imported, undefined, id, 60).changed).toBe(false);
  });

  it('is no method list (an edit is never saved on the bot)', () => {
    expect(SELECTION_METHOD[SWING_PAPER_SRC]).toBeUndefined();
  });
});

describe('swingPickAlert', () => {
  const doc = { date: '20261228', status: 'ok', picks: [{ code: '000050', name: '오공', price: 1040 }, { code: '000040', name: '사공' }] };

  it('alerts today\'s picks once a day (key = date)', () => {
    const ev = swingPickAlert(doc, '20261228', 1);
    expect(ev).toMatchObject({ kind: 'swingPick', key: 'swingPick:20261228', code: '000050', severity: 'info' });
    expect(ev?.title).toContain('2종목');
    expect(ev?.detail).toContain('오공 1,040');
    expect(ev?.detail).toContain('주문 없음');
  });

  it('is silent for another day, a run without picks or a bad document', () => {
    expect(swingPickAlert(doc, '20261229')).toBeNull();
    expect(swingPickAlert({ ...doc, status: 'empty', picks: [] }, '20261228')).toBeNull();
    expect(swingPickAlert({ ...doc, picks: [{ code: 'x' }] }, '20261228')).toBeNull();
    expect(swingPickAlert(null, '20261228')).toBeNull();
  });

  it('is a configurable kind, on by default', () => {
    expect(DEFAULT_BOT_ALERT_CONFIG.kinds.swingPick).toBe(true);
    expect(normalizeBotAlertConfig({ kinds: { swingPick: false } }).kinds.swingPick).toBe(false);
    expect(normalizeBotAlertConfig({ kinds: {} }).kinds.swingPick).toBe(true);
  });
});
