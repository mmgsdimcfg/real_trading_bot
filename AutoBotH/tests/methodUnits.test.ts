import { describe, expect, it } from 'vitest';
import { BLOCK_NOTE_FRESH_MS, liveNotes, parseMethodTargets, runningUnits, targetListToStore, targetsInUse, unitInfos, activeRuleUnit } from '../src/shared/methodUnits';
import { methodRows, methodTotals, filterMethodRows } from '../src/shared/methodBoard';
import type { SymbolSummary } from '../src/shared/types';

const m = (effective: string, running: string | null = effective) => ({ effective, running, pending: running !== null && running !== effective });
/** today's settings (2026-11-27): rule off, Edge AI paper, VWAP real orders */
const today = { strategy: m('normal'), ruleBuy: m('false'), paper: m('paper'), paperLogOnly: m('false'), edgeLive: m('false'), vwapMode: m('paper'), vwapLive: m('true') };
const by = (us: ReturnType<typeof unitInfos>) => Object.fromEntries(us.map((u) => [u.key, u]));

describe('unitInfos', () => {
  it('running bot: each unit says what the bot does, the paper unit of a method with real orders only closes', () => {
    const u = by(unitInfos(today, true));
    expect(u.rule_normal).toMatchObject({ switchOn: false, state: 'stop', entryRunning: false });
    expect(u.edge_paper).toMatchObject({ switchOn: true, state: 'run', entryRunning: true });
    expect(u.edge_live).toMatchObject({ switchOn: false, state: 'stop', locked: '' });
    expect(u.vwap_paper).toMatchObject({ switchOn: false, state: 'closing', entryRunning: false }); // [2026-12-12] real orders run: no new paper buys
    expect(u.vwap_live).toMatchObject({ switchOn: true, state: 'run', entryRunning: true });
    expect(runningUnits(Object.values(u))).toBe(2);
  });

  it('a stored switch is not a running state: bot off / no status / an unreported value never read "실행 중"', () => {
    const off = by(unitInfos(today, false));
    expect(off.vwap_live).toMatchObject({ switchOn: true, state: 'botoff', entryRunning: null });
    expect(off.rule_normal.state).toBe('stop');
    expect(runningUnits(Object.values(off))).toBe(0);
    const none = by(unitInfos(today, null));
    expect(none.vwap_live.state).toBe('unknown');
    const unreported = by(unitInfos({ ...today, vwapLive: m('true', null) }, true)); // the bot runs but did not report the key
    expect(unreported.vwap_live).toMatchObject({ state: 'unknown', entryRunning: null });
    expect(unreported.vwap_paper).toMatchObject({ state: 'unknown', entryRunning: null }); // [2026-12-12] buys only with real orders off
    expect(unreported.edge_paper.state).toBe('run'); // the other methods are not affected
    // [2026-12-13, Codex review] the real-order key missing altogether (not only running=null): the paper unit is unknown too
    const { vwapLive: _gone, ...noLive } = today;
    expect(by(unitInfos(noLive, true)).vwap_paper).toMatchObject({ state: 'unknown', entryRunning: null });
    // AUTO_SELL_MODE not "all": the server buys VWAP on paper even with the switch on
    const stopOnly = by(unitInfos({ ...today, autoSell: m('stop_only') }, true));
    expect(stopOnly.vwap_paper).toMatchObject({ state: 'run', entryRunning: true });
    expect(stopOnly.vwap_live.entryRunning).toBe(false);
    expect(stopOnly.vwap_live.liveBlocked).toMatch(/자동 매도/);       // the control card shows paper with the reason
    // [2026-12-13, Codex re-review] AUTO_SELL_MODE known but not reported by the running bot: the VWAP units are unknown
    const asUnknown = by(unitInfos({ ...today, autoSell: m('all', null) }, true));
    expect(asUnknown.vwap_live.state).toBe('unknown');
    expect(asUnknown.vwap_paper.state).toBe('unknown');
    // the running r003 did not start the real VWAP orders (dry-run / fills ledger): it buys on paper
    const refused = by(unitInfos({ ...today, status: { running: true, snapshot: { live_orders: { edge: false, vwap: false } } } as never }, true));
    expect(refused.vwap_paper).toMatchObject({ state: 'run', entryRunning: true });
    expect(refused.vwap_live).toMatchObject({ state: 'stop', entryRunning: false });
    expect(refused.vwap_live.liveBlocked).toMatch(/dry-run/);
    expect(refused.vwap_live.stateKo).toBe(refused.vwap_live.liveBlocked);
    const started = by(unitInfos({ ...today, status: { running: true, snapshot: { live_orders: { vwap: true } } } as never }, true));
    expect(started.vwap_live.state).toBe('run');
    expect(started.vwap_live.liveBlocked).toBeUndefined();
    // [2026-12-13, Codex / Antigravity re-review]
    const snapOff = { status: { running: true, snapshot: { live_orders: { vwap: false } } } as never };
    // (A) real VWAP orders going out, AUTO_SELL_MODE changed only in the stored settings: still live until the restart
    const liveRun = by(unitInfos({ ...today, autoSell: m('stop_only', 'all'), status: { running: true, snapshot: { live_orders: { vwap: true } } } as never }, true));
    expect(liveRun.vwap_live).toMatchObject({ state: 'pending', entryRunning: true });
    expect(liveRun.vwap_live.liveBlocked).toBeUndefined();
    // (B) the bot runs VWAP on paper by its settings (live off), the live switch was just stored on: waits for the restart
    const toLive = by(unitInfos({ ...today, vwapLive: m('true', 'false'), ...snapOff }, true));
    expect(toLive.vwap_live).toMatchObject({ state: 'pending', entryStored: true, entryRunning: false });
    expect(toLive.vwap_live.liveBlocked).toBeUndefined();
    expect(toLive.vwap_paper.state).toBe('pending');
    // running AUTO_SELL_MODE stop_only, stored all: running paper by the setting (not "dry-run"), the restart turns live on
    const asFix = by(unitInfos({ ...today, autoSell: m('all', 'stop_only'), ...snapOff }, true));
    expect(asFix.vwap_live).toMatchObject({ state: 'pending', entryStored: true, entryRunning: false });
    expect(asFix.vwap_live.liveBlocked).toMatch(/자동 매도.*실행 중/);
    // a dry-run run that the next start drops (r003.env dry_run off): the restart turns the real orders on
    const dryOff = by(unitInfos({ ...today, status: { running: true, dry_run: true, desired: { dry_run: false }, snapshot: { live_orders: { vwap: false } } } as never }, true));
    expect(dryOff.vwap_live).toMatchObject({ state: 'pending', entryStored: true, entryRunning: false });
    expect(dryOff.vwap_live.liveBlocked).toMatch(/dry-run/);
    // [2026-12-13, re-review 2] (Antigravity) the running VWAP trade is off: an AUTO_SELL_MODE reason is not put on it
    const vwapOffRun = by(unitInfos({ ...today, vwapMode: m('paper', 'off'), autoSell: m('all', 'stop_only'), ...snapOff }, true));
    expect(vwapOffRun.vwap_live.state).toBe('pending');
    expect(vwapOffRun.vwap_live.liveBlocked).toBeUndefined();
    // the refusal reason from r003 (live_orders.vwap_refused): fills ledger / settings stay after a restart, dry-run follows r003.env
    const ledger = by(unitInfos({ ...today, status: { running: true, snapshot: { live_orders: { vwap: false, vwap_refused: 'fills_ledger' } } } as never }, true));
    expect(ledger.vwap_live).toMatchObject({ state: 'stop', entryStored: false });
    expect(ledger.vwap_live.liveBlocked).toMatch(/체결 장부/);
    const limits = by(unitInfos({ ...today, status: { running: true, snapshot: { live_orders: { vwap: false, vwap_refused: 'config' } } } as never }, true));
    expect(limits.vwap_live.liveBlocked).toMatch(/한도/);
    const dryStays = by(unitInfos({ ...today, status: { running: true, dry_run: true, desired: { dry_run: true }, snapshot: { live_orders: { vwap: false, vwap_refused: 'dry_run' } } } as never }, true));
    expect(dryStays.vwap_live).toMatchObject({ state: 'stop', entryStored: false });
    expect(dryStays.vwap_live.liveBlocked).toMatch(/dry-run 실행/);
    // the other direction: real orders now, the next start is a dry-run -> they stop after the restart
    const toDry = by(unitInfos({ ...today, status: { running: true, dry_run: false, desired: { dry_run: true }, snapshot: { live_orders: { vwap: true } } } as never }, true));
    expect(toDry.vwap_live).toMatchObject({ state: 'pending', entryRunning: true, entryStored: false });
    const stoppedDry = by(unitInfos({ ...today, status: { running: false, desired: { dry_run: true } } as never }, false));
    expect(stoppedDry.vwap_live.liveBlocked).toMatch(/다음 시작이 dry-run/);
    expect(stoppedDry.vwap_paper.state).toBe('botoff');
    // the bot is stopped: the stored AUTO_SELL_MODE decides
    expect(by(unitInfos({ ...today, autoSell: m('stop_only', null) }, false)).vwap_live.liveBlocked).toMatch(/자동 매도/);
  });

  it('stored differs from running: pending, both ways', () => {
    const on = by(unitInfos({ ...today, ruleBuy: m('true', 'false') }, true));
    expect(on.rule_normal).toMatchObject({ switchOn: true, state: 'pending', entryRunning: false, stateKo: '적용 대기 · 재시작 후 켜짐' });
    const offNext = by(unitInfos({ ...today, vwapLive: m('false', 'true') }, true));
    expect(offNext.vwap_live).toMatchObject({ switchOn: false, state: 'pending', entryRunning: true, stateKo: '실행 중 · 재시작 후 꺼짐' });
  });

  it('locks: real orders need the method on; Edge AI alone locks the rule and the Edge switches; an unknown key locks', () => {
    const methodOff = by(unitInfos({ ...today, vwapMode: m('off'), vwapLive: m('false') }, true));
    expect(methodOff.vwap_live).toMatchObject({ switchOn: false, locked: '' }); // can be switched on (the method goes on first)
    expect(methodOff.vwap_paper).toMatchObject({ switchOn: false, locked: '', state: 'stop' });
    const edgeOnly = by(unitInfos({ ...today, strategy: m('edge') }, true));
    expect(edgeOnly.rule_normal.locked).toBe('Edge AI 단독 모드');
    expect(edgeOnly.edge_live.locked).toBe('단독 모드 · 실전');
    expect(edgeOnly.edge_live.entryRunning).toBe(true);
    expect([edgeOnly.edge_paper.switchOn, edgeOnly.edge_live.switchOn]).toEqual([false, true]); // the mode itself is the real trade
    expect(edgeOnly.vwap_live.locked).toBe('서버 매매 방식이 normal 이 아님');
    const old = by(unitInfos({ strategy: m('normal'), paper: m('paper') }, true)); // a server without the newer keys
    expect(old.vwap_paper).toMatchObject({ switchOn: null, locked: '서버가 이 설정을 모릅니다' });
    expect(old.vwap_live.switchOn).toBeNull();
  });
});

describe('of a method\'s paper and real cards at most one is on', () => {
  it('follows the stored settings: paper, real, or neither', () => {
    const pair = (c: Parameters<typeof unitInfos>[0], k: 'vwap' | 'edge') => {
      const u = by(unitInfos(c, true));
      return [u[`${k}_paper`].switchOn, u[`${k}_live`].switchOn];
    };
    expect(pair(today, 'vwap')).toEqual([false, true]); // VWAP real orders
    expect(pair(today, 'edge')).toEqual([true, false]); // Edge AI paper
    expect(pair({ ...today, vwapLive: m('false') }, 'vwap')).toEqual([true, false]);
    expect(pair({ ...today, vwapMode: m('off'), vwapLive: m('false') }, 'vwap')).toEqual([false, false]);
    // real orders stored on while the method itself is off: nothing runs, nothing is shown on
    expect(pair({ ...today, vwapMode: m('off'), vwapLive: m('true') }, 'vwap')).toEqual([false, false]);
    expect(pair({ ...today, edgeLive: m('true') }, 'edge')).toEqual([false, true]);
    // a real-orders flag left while the method is off is not "pending" on the real card
    const left = by(unitInfos({ ...today, paper: m('off'), edgeLive: m('true') }, true));
    expect(left.edge_live).toMatchObject({ switchOn: false, state: 'stop', entryStored: false });
    // Edge AI paper on but candidates only: the card says it buys nothing on paper
    const logOnly = by(unitInfos({ ...today, paperLogOnly: m('true') }, true));
    expect(logOnly.edge_paper).toMatchObject({ switchOn: true, stateKo: '후보 기록만 (가상 매수 안 함)' });
  });
});

describe('what the bot itself said overrides the settings', () => {
  it('dry-run, a "new buys off" start line and a recent block line stop a real unit from reading "실행 중"', () => {
    expect(by(unitInfos(today, true, { dryRun: true })).vwap_live).toMatchObject({ state: 'stop', entryRunning: false, stateKo: '주문 안 함 (dry-run)' });
    expect(by(unitInfos(today, true, { liveNote: { vwap: 'off' } })).vwap_live).toMatchObject({ state: 'stop', entryRunning: false });
    expect(by(unitInfos(today, true, { liveNote: { vwap: 'blocked' } })).vwap_live).toMatchObject({ state: 'closing', entryRunning: false });
    expect(by(unitInfos(today, true, { liveNote: { vwap: 'on' } })).vwap_live).toMatchObject({ state: 'run', entryRunning: true, stateKo: '실행 중 (설정 기준)' });
    expect(by(unitInfos(today, true, { dryRun: true })).edge_paper.state).toBe('run'); // paper trading is not an order
  });
  it('Edge AI real orders with the Edge AI trade itself off in the running bot are not running', () => {
    const u = by(unitInfos({ ...today, paper: m('off'), edgeLive: m('true') }, true));
    expect(u.edge_live.entryRunning).toBe(false);
    expect(u.edge_live).toMatchObject({ switchOn: false, locked: '' });
  });
});

describe('rule units: Normal / Extended (2026-11-29)', () => {
  const base = { ...today, ruleBuy: m('true') };
  it('one of the two is on: the stored variant', () => {
    const n = by(unitInfos({ ...base, ruleVariant: m('normal') }, true));
    expect(n.rule_normal).toMatchObject({ switchOn: true, state: 'run', entryRunning: true, locked: '' });
    expect(n.rule_ext).toMatchObject({ switchOn: false, state: 'stop', entryRunning: false, locked: '' });
    const e = by(unitInfos({ ...base, ruleVariant: m('extended') }, true));
    expect(e.rule_normal).toMatchObject({ switchOn: false, state: 'stop' });
    expect(e.rule_ext).toMatchObject({ switchOn: true, state: 'run', entryRunning: true });
    expect(activeRuleUnit({ ruleVariant: m('extended') }, true)).toBe('rule_ext');
  });
  it('a variant change waits for the restart: the running one runs, the stored one is pending', () => {
    const u = by(unitInfos({ ...base, ruleVariant: m('extended', 'normal') }, true));
    expect(u.rule_normal).toMatchObject({ switchOn: false, state: 'pending', entryRunning: true });
    expect(u.rule_ext).toMatchObject({ switchOn: true, state: 'pending', entryRunning: false });
    expect(activeRuleUnit({ ruleVariant: m('extended', 'normal') }, true)).toBe('rule_normal');
    expect(activeRuleUnit({ ruleVariant: m('extended', 'normal') }, false)).toBe('rule_ext');
  });
  it('rule buys off: both off; a server without the variant key: Extended is locked', () => {
    const off = by(unitInfos({ ...today, ruleVariant: m('extended') }, true));
    expect(off.rule_normal.switchOn).toBe(false);
    expect(off.rule_ext).toMatchObject({ switchOn: false, state: 'stop' });
    const old = by(unitInfos(base, true));
    expect(old.rule_normal).toMatchObject({ switchOn: true, state: 'run', locked: '' });
    expect(old.rule_ext).toMatchObject({ switchOn: false, locked: '서버가 이 설정을 모릅니다' });
    expect(activeRuleUnit({}, true)).toBe('rule_normal');
  });
});

describe('method targets', () => {
  const data = { values: { RULE_TARGET_CODES: { effective: [], running: [], pending: false }, VWAP_TARGET_CODES: { effective: ['237690', '005930'], running: [], pending: true } } };
  it('reads stored and running lists, a method the server does not know is absent', () => {
    const t = parseMethodTargets(data);
    expect(t.rule).toEqual({ effective: [], running: [], pending: false });
    expect(t.vwap).toEqual({ effective: ['005930', '237690'], running: [], pending: true });
    expect(t.edge).toBeUndefined();
    expect(targetsInUse(t.vwap)).toEqual({ list: [], from: 'running' }); // the running bot still buys everything
    expect(targetsInUse({ effective: ['005930'], running: null, pending: false })).toEqual({ list: ['005930'], from: 'stored' });
    expect(targetsInUse(undefined).from).toBe('none');
    // the bot runs but did not report its list: the stored list is not used to mark rows
    expect(targetsInUse({ effective: ['005930'], running: null, pending: false }, true)).toEqual({ list: [], from: 'unknown' });
  });
  it('picking everything or nothing stores no list; a kept code outside the watchlist stays', () => {
    const watched = ['000001', '000002', '000003'];
    expect(targetListToStore(new Set(watched), watched)).toEqual([]);
    expect(targetListToStore(new Set(), watched)).toEqual([]);
    expect(targetListToStore(new Set(['000002', '000001']), watched)).toEqual(['000001', '000002']);
    expect(targetListToStore(new Set([...watched, '999999']), watched)).toEqual(['000001', '000002', '000003', '999999']);
    expect(targetListToStore(new Set(['000001', 'bad']), watched)).toEqual(['000001']);
  });
  it('rows outside the list in use are marked and not counted as targets', () => {
    const sym = (code: string): SymbolSummary => ({ code, name: code, watch: 'active', furthestOrderToday: -1, blockCounts: {}, sellCounts: {}, realizedKrw: 0, evalCount: 0 });
    const rows = methodRows('vwap', { symbols: [sym('000001'), sym('000002'), sym('000003')], trades: [], targets: ['000002'] });
    expect(rows.filter((r) => r.notTarget).map((r) => r.code)).toEqual(['000001', '000003']);
    expect(methodTotals(rows).targets).toBe(1);
    expect(filterMethodRows(rows, 'target').map((r) => r.code)).toEqual(['000002']);
    expect(methodRows('vwap', { symbols: [sym('000001')], trades: [], targets: [] })[0].notTarget).toBe(false);
  });
});

describe('liveNotes', () => {
  const n = (strategy: 'edge' | 'vwap', kind: string, lastTs: number, mode = 'live') => ({ strategy, kind, lastTs, mode });
  it('the newest start line per strategy; a block line counts only while it is fresh; paper lines are ignored', () => {
    const ref = 100 * 60_000;
    expect(liveNotes([n('vwap', 'on', 0), n('vwap', 'blocked', ref - 1000), n('edge', 'off', 0), n('edge', 'on', 0, 'paper')], ref)).toEqual({ vwap: 'blocked', edge: 'off' });
    expect(liveNotes([n('vwap', 'on', 0), n('vwap', 'blocked', ref - BLOCK_NOTE_FRESH_MS - 1)], ref)).toEqual({ vwap: 'on' });
    expect(liveNotes(undefined, ref)).toEqual({});
    // [2026-12-14] r003's "신규 매수 재개" ends the stop at once (not 11 minutes later); a resume without a stop changes nothing
    expect(liveNotes([n('vwap', 'on', 0), n('vwap', 'blocked', ref - 2000), n('vwap', 'resumed', ref - 1000)], ref)).toEqual({ vwap: 'on' });
    expect(liveNotes([n('vwap', 'on', 0), n('vwap', 'resumed', ref - 3000), n('vwap', 'blocked', ref - 1000)], ref)).toEqual({ vwap: 'blocked' });
    expect(liveNotes([n('edge', 'off', 0), n('edge', 'resumed', ref - 1000)], ref)).toEqual({ edge: 'off' });
    expect(parseStrategyNote('신규 매수 재개 | UNRESOLVED_ORDER_HOLD 풀림')).toEqual({ kind: 'resumed', text: 'UNRESOLVED_ORDER_HOLD 풀림' });
  });
});

import { methodMembership, parseDayTargets } from '../src/shared/methodUnits';
import { parseStrategyNote } from '../src/shared/strategyEvents';
import { liveBlocks } from '../src/shared/methodUnits';
import { blockShortKo } from '../src/shared/strategyEvents';
import { DayEngine } from '../src/shared/engine';
import type { ConditionsDoc } from '../src/shared/types';

describe('[2026-12-14] liveBlocks / blockShortKo (매매 결과 비교판의 중단 이유)', () => {
  const ref = 100 * 60_000;
  const on = parseStrategyNote('신규 매수 켜짐 | 1회 600,000원 동시 5 하루 20회 손실 한도 50,000원 | NXT 장전 08:00~08:40 / 장후 15:35~19:30 매수 | VWAP 보유·주문 중: 141000 (청산은 계속)');
  const blk = (text: string, lastTs: number) => ({ strategy: 'vwap' as const, mode: 'live', kind: 'blocked', text, lastTs });
  it('the start line keeps the NXT after-session start', () => {
    expect(on).toMatchObject({ kind: 'on', after: '15:35' });
    expect(parseStrategyNote('신규 매수 켜짐 | 1회 600,000원')).toEqual({ kind: 'on', text: '1회 600,000원' });
  });
  it('why the strategy is stopped now: the newest fresh block line, with the after-session start', () => {
    const notes = [{ strategy: 'vwap' as const, mode: 'live', lastTs: 0, ...on }, blk('ENTRY_WINDOW_CLOSED_14:30', ref - 1000)];
    expect(liveBlocks(notes, ref)).toEqual({ vwap: { why: 'ENTRY_WINDOW_CLOSED_14:30', after: '15:35' } });
    expect(liveBlocks([...notes, { strategy: 'vwap', mode: 'live', kind: 'resumed', text: 'x 풀림', lastTs: ref - 500 }], ref)).toEqual({});
    expect(liveBlocks([notes[0], blk('ENTRY_WINDOW_CLOSED_14:30', ref - 15 * 60_000)], ref)).toEqual({});   // stale
    expect(liveBlocks([notes[0], blk('UNRESOLVED_ORDER_HOLD', ref - 3000), blk('ENTRY_WINDOW_CLOSED_14:30', ref - 1000)], ref).vwap?.why).toBe('ENTRY_WINDOW_CLOSED_14:30');
  });
  it('the closed buy window is the schedule (with the later after-session start only); other reasons stay a stop', () => {
    expect(blockShortKo('ENTRY_WINDOW_CLOSED_14:30', '15:35')).toEqual({ label: '매수 시간 끝 (14:30) · 장후 15:35부터', scheduled: true });
    expect(blockShortKo('ENTRY_WINDOW_CLOSED_19:30', '15:35')).toEqual({ label: '매수 시간 끝 (19:30)', scheduled: true });
    expect(blockShortKo('ENTRY_WINDOW_CLOSED_14:30')).toEqual({ label: '매수 시간 끝 (14:30)', scheduled: true });
    expect(blockShortKo('UNRESOLVED_ORDER_HOLD')).toEqual({ label: '신규 매수 중단 · 확인 안 된 주문 대기', scheduled: false });
    expect(blockShortKo('SOMETHING_NEW')).toEqual({ label: '신규 매수 중단', scheduled: false });
    expect(blockShortKo('NO_FILL_LEDGER').label).toBe('신규 매수 중단 · 체결 장부 없음');   // (Codex 70)
  });
  it('(Codex 70) a start line with another after-session start is a new note (not merged into the old one)', () => {
    const e = new DayEngine('20261214', { buy: [], sell: [] } as unknown as ConditionsDoc);
    e.feedMainLines([
      '2026-12-14 09:00:00,000 [INFO]   [VWAP LIVE   ] 신규 매수 켜짐 | 1회 600,000원 | NXT 장전 08:00~08:40 / 장후 15:35~19:30 매수',
      '2026-12-14 15:00:00,000 [INFO]   [VWAP LIVE   ] 신규 매수 켜짐 | 1회 600,000원',
    ]);
    const on = (e.snapshot().strategyNotes || []).filter((n) => n.kind === 'on');
    expect(on.map((n) => n.after)).toEqual(['15:35', undefined]);
    const t = Date.parse('2026-12-14T15:00:00+09:00');
    expect(liveBlocks([...on, { strategy: 'vwap', mode: 'live', kind: 'blocked', text: 'ENTRY_WINDOW_CLOSED_14:30', lastTs: t + 60_000 }], t + 120_000, t - 1000))
      .toEqual({ vwap: { why: 'ENTRY_WINDOW_CLOSED_14:30' } });
  });
});

describe('[2026-11-30] methodMembership (타임라인 매매 방식 탭)', () => {
  it('no list / unknown = every symbol; a list = its codes; no code = false', () => {
    const none = methodMembership(undefined, false);
    expect(none('rule', 'A')).toBe(true);
    expect(none('vwap', 'B')).toBe(true);
    expect(none('rule', null)).toBe(false);
    expect(none('rule', '')).toBe(false);
    const m = methodMembership({ rule: { effective: ['A'], running: ['A'], pending: false }, edge: { effective: [], running: [], pending: false } }, true);
    expect(m('rule', 'A')).toBe(true);
    expect(m('rule', 'B')).toBe(false);
    expect(m('edge', 'B')).toBe(true);
    expect(m('vwap', 'B')).toBe(true);
    // the bot runs but did not report its list: cannot tell -> every symbol
    expect(methodMembership({ rule: { effective: ['A'], running: null, pending: false } }, true)('rule', 'B')).toBe(true);
    // the bot is off: the stored list
    expect(methodMembership({ rule: { effective: ['A'], running: null, pending: false } }, false)('rule', 'B')).toBe(false);
  });
});

describe('[2026-12-11] rule paper units (가상 / 실전 - 2026-12-12 one of the two)', () => {
  it('handles standalone rule paper, parallel live+paper, and legacy servers', () => {
    const paperOnly = by(unitInfos({ ...today, ruleBuy: m('false'), rulePaperMode: m('paper'), ruleVariant: m('extended') }, true));
    expect(paperOnly.rule_ext_paper).toMatchObject({ switchOn: true, state: 'run', entryRunning: true, locked: '' });
    expect(paperOnly.rule_ext).toMatchObject({ switchOn: false, state: 'stop', entryRunning: false });
    expect(paperOnly.rule_normal_paper).toMatchObject({ switchOn: false, state: 'stop', entryRunning: false });

    const parallel = by(unitInfos({ ...today, ruleBuy: m('true'), rulePaperMode: m('paper'), ruleVariant: m('normal') }, true));
    expect(parallel.rule_normal).toMatchObject({ switchOn: true, state: 'run', entryRunning: true });
    // [2026-12-12] (user) with the real rule buys on the paper book buys nothing new: its unit is closing, not running
    expect(parallel.rule_normal_paper).toMatchObject({ switchOn: false, state: 'closing', entryRunning: false });

    const legacy = by(unitInfos({ ...today, ruleBuy: m('true'), ruleVariant: m('normal') }, true));
    expect(legacy.rule_normal).toMatchObject({ switchOn: true, state: 'run', locked: '' });
    expect(legacy.rule_normal_paper).toMatchObject({ switchOn: null, locked: '서버가 이 설정을 모릅니다' });
  });
});

// [2026-12-21] (user: 타임라인 VRM 탭 = VRM 대상 종목) the VRM list is read and used like the three methods'
describe('VRM target list', () => {
  const val = (effective: string[], running: string[] | null) => ({ effective, running, pending: false });
  it('parseMethodTargets / parseDayTargets read VRM_TARGET_CODES; methodMembership answers vrm', () => {
    const t = parseMethodTargets({ values: { VWAP_TARGET_CODES: val(['000002', '000001'], ['000001', '000002']), VRM_TARGET_CODES: val(['000003'], ['000003']) } });
    expect(t.vrm).toEqual({ effective: ['000003'], running: ['000003'], pending: false });
    const inM = methodMembership(t, true);
    expect(inM('vrm', '000003')).toBe(true);
    expect(inM('vrm', '000001')).toBe(false);
    expect(inM('vwap', '000001')).toBe(true);
    // no VRM list known (an older server): every symbol, as for the other methods
    expect(methodMembership({}, true)('vrm', '000009')).toBe(true);
    expect(parseDayTargets({ values: { VRM_TARGET_CODES: { codes: ['000004'] } } }).vrm?.running).toEqual(['000004']);
  });
});

// [2026-12-25] AutoBotH tests the AutoBotHtsH copy does not have (kept when the method screens were synced)
describe('liveNotes', () => {
  const n = (strategy: 'edge' | 'vwap', kind: string, lastTs: number, mode = 'live') => ({ strategy, kind, lastTs, mode });
  it('the newest start line per strategy; a block line counts only while it is fresh; paper lines are ignored', () => {
    const ref = 100 * 60_000;
    expect(liveNotes([n('vwap', 'on', 0), n('vwap', 'blocked', ref - 1000), n('edge', 'off', 0), n('edge', 'on', 0, 'paper')], ref)).toEqual({ vwap: 'blocked', edge: 'off' });
    expect(liveNotes([n('vwap', 'on', 0), n('vwap', 'blocked', ref - BLOCK_NOTE_FRESH_MS - 1)], ref)).toEqual({ vwap: 'on' });
    expect(liveNotes(undefined, ref)).toEqual({});
  });
});

describe('parseDayTargets (2026-12-05: a past day uses that day\'s lists)', () => {
  it('uses the day lists whether a bot runs now or not; empty = whole scope; a missing method = every symbol', () => {
    const t = parseDayTargets({ ok: true, values: { RULE_TARGET_CODES: { codes: ['000002', '000001'] }, EDGE_TARGET_CODES: { codes: [] } } });
    expect(t.rule).toEqual({ effective: ['000001', '000002'], running: ['000001', '000002'], pending: false });
    const inM = methodMembership(t, true);
    expect(inM('rule', '000001')).toBe(true);
    expect(inM('rule', '000003')).toBe(false);
    expect(inM('edge', '000003')).toBe(true);
    expect(inM('vwap', '000003')).toBe(true);
    expect(parseDayTargets(null)).toEqual({});
  });
});
