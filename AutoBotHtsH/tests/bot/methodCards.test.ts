/*
 * Update log
 * - [2026-12-02] type=test - (user 2026-12-02) the three method cards: a method's on state / which of its pair is on, and the lock
 *   (method switches only while r003 is stopped)
 */
import { describe, expect, it } from 'vitest';
import { methodCardBanner, methodCardMode, methodLock, methodState, ruleModeOf } from '../../src/bot/renderer/src/components/MethodCards';
import { runningUnitsKo, unitInfos, type UnitInfo, type UnitKey } from '../../src/bot/shared/methodUnits';
import { strategyModeKo, strategyModes } from '../../src/bot/shared/strategy';

const u = (key: UnitKey, switchOn: boolean | null): UnitInfo =>
  ({ key, method: key.startsWith('rule') ? 'rule' : key.startsWith('edge') ? 'edge' : 'vwap', mode: key.endsWith('live') ? 'live' : 'paper', switchOn, locked: '', entryStored: null, entryRunning: null, state: 'stop', stateKo: '' }) as UnitInfo;

describe('[2026-12-02] method cards', () => {
  it('on state and the picked half of the pair', () => {
    const units = [u('rule_normal', false), u('rule_ext', true), u('edge_paper', false), u('edge_live', false), u('vwap_paper', true), u('vwap_live', false)];
    expect(methodState(units, 'rule')).toEqual({ on: true, pick: 1 });
    expect(methodState(units, 'edge')).toEqual({ on: false, pick: null });
    expect(methodState(units, 'vwap')).toEqual({ on: true, pick: 0 });
    expect(methodState([u('edge_paper', null), u('edge_live', false)], 'edge')).toEqual({ on: null, pick: null });
  });
  it('switches only while r003 is stopped', () => {
    expect(methodLock(false)).toBe('');
    expect(methodLock(true)).toMatch(/정지/);
    expect(methodLock(null)).not.toBe('');
  });
  it('detects rule paper-only and live(+paper) modes cleanly', () => {
    const paperUnits = [u('rule_normal_paper', true), u('rule_normal', false), u('rule_ext_paper', false), u('rule_ext', false)];
    expect(methodState(paperUnits, 'rule')).toEqual({ on: true, pick: 0 });
    expect(ruleModeOf(paperUnits)).toBe('paper');
    const liveUnits = [u('rule_normal_paper', false), u('rule_normal', false), u('rule_ext_paper', false), u('rule_ext', true)];
    expect(methodState(liveUnits, 'rule')).toEqual({ on: true, pick: 1 });
    expect(ruleModeOf(liveUnits)).toBe('live');
    const offUnits = [u('rule_normal_paper', false), u('rule_normal', false), u('rule_ext_paper', false), u('rule_ext', false)];
    expect(methodState(offUnits, 'rule')).toEqual({ on: false, pick: null });
    expect(ruleModeOf(offUnits)).toBeNull();
  });
  it('formats method card banners for live, paper, off, bot stopped, and pending off states', () => {
    const runState = { ...u('rule_ext', true), state: 'run', stateKo: '실행 중' } as UnitInfo;
    const base = { isExt: false, paperLogOnly: false, unitLock: '' };
    expect(methodCardBanner({ ...base, method: 'rule', mode: 'live', running: true, isExt: true, state: runState })).toEqual({
      tone: 'live', eyebrow: '규칙 매매 · 실행 중', headline: '실전 매매 중', sub: '실제 계좌로 주문합니다 · 조건값 Extended', pending: false,
    });
    expect(methodCardBanner({ ...base, method: 'edge', mode: 'off', running: false, state: null })).toEqual({
      tone: 'off', eyebrow: 'Edge AI 매매 · 정지', headline: '꺼짐', sub: '신규 매수도, 보유분 매도도 하지 않음', pending: false,
    });
    const vwapRun = { ...u('vwap_paper', true), state: 'run', stateKo: '실행 중' } as UnitInfo;
    expect(methodCardBanner({ ...base, method: 'vwap', mode: 'paper', running: true, state: vwapRun })).toEqual({
      tone: 'paper', eyebrow: 'VWAP 매매 · 실행 중', headline: '가상 매매 중', sub: '실제 주문 없이 기록만 합니다', pending: false,
    });
    const botOff = { ...u('rule_ext', true), state: 'botoff', stateKo: '봇 꺼짐' } as UnitInfo;
    expect(methodCardBanner({ ...base, method: 'rule', mode: 'live', running: false, state: botOff })).toMatchObject({
      tone: 'live', eyebrow: '규칙 매매 · 봇 꺼짐', headline: '실전 매매',
    });
    const pendingOff = { ...u('edge_live', false), state: 'pending', stateKo: '재시작 후 꺼짐' } as UnitInfo;
    expect(methodCardBanner({ ...base, method: 'edge', mode: 'off', running: false, state: pendingOff })).toMatchObject({
      tone: 'off', eyebrow: 'Edge AI 매매 · 재시작 후 꺼짐', headline: '꺼짐', pending: true,
    });
    // [2026-12-13] VWAP real-order switch on, but the VWAP trade buys on paper: the reason and what happens to the orders
    expect(methodCardBanner({ ...base, method: 'vwap', mode: 'paper', running: true, state: vwapRun, liveBlocked: '자동 매도 방식이 all 이 아님 · 신규 매수는 가상 (실전 보유분은 실제 주문으로 청산)' }))
      .toMatchObject({ tone: 'paper', headline: '가상 매매 중', sub: '실전 스위치 켜짐 · 자동 매도 방식이 all 이 아님 · 신규 매수는 가상 (실전 보유분은 실제 주문으로 청산)' });
    // [2026-12-13, Codex re-review] not reported / not read: no order note
    expect(methodCardBanner({ ...base, method: 'vwap', mode: 'unknown', running: true, state: null })).toMatchObject({ tone: 'off', headline: '확인 안 됨' });
    expect(methodCardBanner({ ...base, method: 'vwap', mode: 'unknown', running: true, state: null }).sub).not.toMatch(/실제 계좌/);
    expect(methodCardBanner({ ...base, method: 'vwap', mode: 'loading', running: false, state: null }).headline).toBe('확인 중');
    // a live switch without new real orders (dry-run ...): live tone, no "주문합니다"
    expect(methodCardBanner({ ...base, method: 'rule', mode: 'live_idle', running: true, state: { ...runState, state: 'stop', stateKo: '주문 안 함 (dry-run)' } }))
      .toMatchObject({ tone: 'live', eyebrow: '규칙 매매 · 주문 안 함 (dry-run)', headline: '실전 매매', sub: '실전 스위치 켜짐 · 신규 실제 주문 없음 · 조건값 Normal' });
  });
});

// ---- [2026-12-13, Codex / Antigravity re-review] one ControlState -> strategyModes -> unitInfos -> methodCardMode -> banner ----
const m = (effective: string, running: string | null = effective) => ({ effective, running, pending: running !== null && running !== effective });
/** VWAP real orders on, rule off, Edge AI paper; the bot runs with a known snapshot */
const vwapLiveDay = { strategy: m('normal'), ruleBuy: m('false'), rulePaperMode: m('off'), ruleVariant: m('normal'), paper: m('paper'), paperLogOnly: m('false'), edgeLive: m('false'), vwapMode: m('paper'), vwapLive: m('true'), autoSell: m('all') };
type Ctl = Parameters<typeof unitInfos>[0];
const runSt = (extra: Record<string, unknown> = {}, lo: Record<string, unknown> | null = { edge: false, vwap: true, vwap_refused: '' }) =>
  ({ running: true, applied_state_known: true, dry_run: false, desired: { dry_run: false }, snapshot: { live_orders: lo }, ...extra }) as never;
const card = (c: Ctl, method: 'rule' | 'edge' | 'vwap', running: boolean | null = c.status ? (c.status as { running?: boolean }).running ?? null : null) => {
  const units = unitInfos(c, running, { dryRun: !!(c.status as { dry_run?: boolean } | undefined)?.dry_run });
  const cm = methodCardMode({ method, units, botRunning: running });
  const pair = method === 'rule' ? ['rule_normal', 'rule_ext'] : [`${method}_paper`, `${method}_live`];
  const ua = units.find((x) => x.key === pair[0])!;
  const ub = units.find((x) => x.key === pair[1])!;
  const all = units.filter((x) => x.method === method);
  const state = all.find((x) => x.state === 'pending' && x.entryRunning === true) || all.find((x) => x.state === 'pending') || (method === 'rule' ? all.find((x) => x.mode === 'live' && (x.switchRunning ?? x.switchOn)) || ua : cm.mode === 'live' || cm.mode === 'live_idle' ? ub : ua);
  return { cm, units, banner: methodCardBanner({ method, mode: cm.mode, running: cm.running, isExt: false, paperLogOnly: false, state, unitLock: '', liveBlocked: cm.liveBlocked, afterRestart: cm.afterRestart, lastRun: cm.lastRun, idleWhy: cm.idleWhy }) };
};

describe('[2026-12-13] method card chain: what runs now, what the restart changes', () => {
  it('(Codex high 1) VWAP real orders running, the VWAP trade stored off: live until the restart, then off', () => {
    const { cm, banner } = card({ ...vwapLiveDay, vwapMode: m('off', 'paper'), vwapLive: m('false', 'true'), status: runSt() }, 'vwap');
    expect(cm.mode).toBe('live');
    expect(banner).toMatchObject({ tone: 'live', headline: '실전 매매 중', pending: true, eyebrow: 'VWAP 매매 · 실행 중 · 재시작 대기' });
    expect(banner.sub).toBe('실제 계좌로 주문합니다 · 재시작 후 꺼짐');
  });
  it('(Codex high 2) the bot runs, its snapshot not there: 확인 안 됨, no order note (stored switch live)', () => {
    const { cm, banner } = card({ ...vwapLiveDay, status: runSt({ applied_state_known: false, snapshot: null }) }, 'vwap');
    expect(cm.mode).toBe('unknown');
    expect(banner.headline).toBe('확인 안 됨');
    expect(banner.sub).not.toMatch(/실제 계좌/);
    expect(runningUnitsKo(card({ ...vwapLiveDay, status: runSt({ applied_state_known: false, snapshot: null }) }, 'vwap').units)).toBe('확인 불가');
  });
  it('(Codex medium 3 / Antigravity 2) the four restart changes of the VWAP live switch', () => {
    // live -> the next start is a dry-run: paper after the restart
    const toDry = card({ ...vwapLiveDay, status: runSt({ desired: { dry_run: true } }) }, 'vwap');
    expect(toDry.cm).toMatchObject({ mode: 'live', afterRestart: '가상 매매 (다음 시작이 dry-run)' });
    // live -> AUTO_SELL_MODE stop_only stored
    const toStop = card({ ...vwapLiveDay, autoSell: m('stop_only', 'all'), status: runSt() }, 'vwap');
    expect(toStop.cm).toMatchObject({ mode: 'live', afterRestart: '가상 매매 (자동 매도 방식이 all 이 아님)' });
    expect(toStop.banner.sub).toBe('실제 계좌로 주문합니다 · 재시작 후 가상 매매 (자동 매도 방식이 all 이 아님)');
    // a dry-run run -> the next start is not: live after the restart
    const fromDry = card({ ...vwapLiveDay, status: runSt({ dry_run: true }, { edge: false, vwap: false, vwap_refused: 'dry_run' }) }, 'vwap');
    expect(fromDry.cm).toMatchObject({ mode: 'paper', afterRestart: '실전 매매' });
    expect(fromDry.banner.sub).toMatch(/^실전 스위치 켜짐 · 봇이 실전 주문을 켜지 않음 \(dry-run 실행\) · 신규 매수는 가상 \(주문 없음\)/);
    expect(fromDry.banner.sub).toMatch(/재시작 후 실전 매매$/);
    // AUTO_SELL_MODE stop_only running -> all stored
    const fromStop = card({ ...vwapLiveDay, autoSell: m('all', 'stop_only'), status: runSt({}, { edge: false, vwap: false, vwap_refused: 'config' }) }, 'vwap');
    expect(fromStop.cm).toMatchObject({ mode: 'paper', afterRestart: '실전 매매' });
    expect(fromStop.banner.sub).toMatch(/자동 매도 방식이 all 이 아님 \(실행 중\) · 신규 매수는 가상 \(실전 보유분은 실제 주문으로 청산\)/);
  });
  it('(Antigravity 1) VWAP off in the running bot, the live switch stored on but blocked: off now, paper after the restart', () => {
    const { cm, banner } = card({ ...vwapLiveDay, vwapMode: m('paper', 'off'), autoSell: m('stop_only'), status: runSt({}, { edge: false, vwap: false, vwap_refused: 'off' }) }, 'vwap');
    expect(cm).toMatchObject({ mode: 'off', afterRestart: '가상 매매 (자동 매도 방식이 all 이 아님)' });
    expect(banner).toMatchObject({ tone: 'off', headline: '꺼짐', pending: true, eyebrow: 'VWAP 매매 · 정지 · 재시작 대기' });
    expect(banner.sub).not.toMatch(/실제 계좌/);
  });
  it('(Codex medium 4) the run said its real VWAP orders are on: live even with AUTO_SELL_MODE unreported', () => {
    const { cm, units } = card({ ...vwapLiveDay, autoSell: m('all', null), status: runSt() }, 'vwap');
    expect(strategyModes({ ...vwapLiveDay, autoSell: m('all', null), status: runSt() }).vwap).toMatchObject({ live: true, paper: false });
    expect(cm.mode).toBe('live');
    expect(units.find((x) => x.key === 'vwap_live')).toMatchObject({ entryRunning: true, stateKo: '실행 중' });   // the bot's own word
    // and off when it said so, whatever the settings
    expect(strategyModes({ ...vwapLiveDay, status: runSt({}, { edge: false, vwap: false, vwap_refused: 'fills_ledger' }) }).vwap).toMatchObject({ live: false, paper: true });
  });
  it('(Codex medium 5) a dry-run run: no method reads "실제 매매", the rule live unit waiting for the restart says no order', () => {
    const c = { ...vwapLiveDay, ruleBuy: m('true'), edgeLive: m('true'), status: runSt({ dry_run: true, desired: { dry_run: true } }, { edge: false, vwap: false, vwap_refused: 'dry_run' }) };
    const sm = strategyModes(c);
    expect(strategyModeKo(sm.rule)).toBe('주문 안 함 (dry-run)');
    expect(strategyModeKo(sm.edge)).toBe('주문 안 함 (dry-run)');
    expect(sm.vwap).toMatchObject({ live: false, paper: true });
    expect(card(c, 'rule').banner).toMatchObject({ tone: 'live', headline: '실전 매매', eyebrow: '규칙 매매 · 주문 안 함 (dry-run)',
      sub: '실전 스위치 켜짐 · 주문 안 함 (dry-run) · 조건값 Normal' });
    expect(card(c, 'edge').banner.sub).toBe('실전 스위치 켜짐 · 주문 안 함 (dry-run)');
    expect(card(c, 'rule').banner.sub).not.toMatch(/실제 계좌/);
    // the rule live switch stored on while the run (dry) had it off: waits for the restart, still no order then
    const ruleNext = card({ ...c, ruleBuy: m('true', 'false') }, 'rule');
    expect(ruleNext.units.find((x) => x.key === 'rule_normal')).toMatchObject({ state: 'stop', entryStored: false, stateKo: '주문 안 함 (다음 시작 dry-run)' });
    // the bot is stopped, the next start a dry-run
    const stopped = { ...vwapLiveDay, ruleBuy: m('true', null), status: { running: false, desired: { dry_run: true } } as never };
    expect(strategyModeKo(strategyModes(stopped).rule)).toBe('주문 안 함 (dry-run)');
    expect(unitInfos(stopped, false).find((x) => x.key === 'rule_normal')!.stateKo).toBe('주문 안 함 (다음 시작 dry-run)');
  });
  it('(Codex medium 7) the bot stopped: the last run refused the real VWAP orders (fills ledger) - said on the live card', () => {
    const stopped = (lr: Record<string, unknown>) => ({ ...vwapLiveDay, vwapLive: m('true', null), vwapMode: m('paper', null), autoSell: m('all', null),
      status: { running: false, desired: { dry_run: false }, last_run: { live_orders: lr } } as never });
    const ledger = card(stopped({ edge: false, vwap: false, vwap_refused: 'fills_ledger' }), 'vwap', false);
    expect(ledger.cm.mode).toBe('live');
    // a stopped bot's unreported running values say nothing: the summary follows the stored settings
    expect(strategyModeKo(strategyModes(stopped({ vwap: true })).vwap)).toBe('실제 매매');
    expect(ledger.banner.sub).toBe('실제 계좌로 주문합니다 · 지난 실행에서 실전 주문이 켜지지 않음 (체결 장부 없음 / 손상) - 다음 시작도 같을 수 있음');
    // a switch that was off then / a dry-run then says nothing about the next start
    expect(card(stopped({ vwap: false, vwap_refused: 'off' }), 'vwap', false).cm.lastRun).toBeUndefined();
    expect(card(stopped({ vwap: false, vwap_refused: 'dry_run' }), 'vwap', false).cm.lastRun).toBeUndefined();
    expect(card(stopped({ vwap: true, vwap_refused: '' }), 'vwap', false).cm.lastRun).toBeUndefined();
  });
  it('the bot stopped: the stored mode, no restart note; the paper VWAP with AUTO_SELL_MODE stop_only stored says why', () => {
    const st = { running: false, desired: { dry_run: false } } as never;
    expect(card({ ...vwapLiveDay, status: st }, 'vwap', false).cm).toEqual({ mode: 'live', running: false });
    const blocked = card({ ...vwapLiveDay, autoSell: m('stop_only', null), status: st }, 'vwap', false);
    expect(blocked.cm.mode).toBe('paper');
    expect(blocked.banner.sub).toBe('실전 스위치 켜짐 · 자동 매도 방식이 all 이 아님 · 신규 매수는 가상 (실전 보유분은 실제 주문으로 청산)');
  });
  it('rule: live rule buys running, paper stored -> live now, paper after the restart', () => {
    const c = { ...vwapLiveDay, ruleBuy: m('false', 'true'), rulePaperMode: m('paper', 'off'), status: runSt() };
    expect(card(c, 'rule').cm).toMatchObject({ mode: 'live', afterRestart: '가상 매매' });
  });
});
