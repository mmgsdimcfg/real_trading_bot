/*
 * Update log
 * - [2026-12-15] type=test - (user) optionLockNotes: why a not-picked option cannot be picked, shown on the card
 * - [2026-12-02] type=test - (user 2026-12-02) the three method cards: a method's on state / which of its pair is on, and the lock
 *   (method switches only while r003 is stopped)
 */
import { describe, expect, it } from 'vitest';
import { methodBannerArgs, methodCardBanner, methodCardMode, methodLock, methodState, offHoldNote, optionLockNotes, offHoldings, offHoldingsKo, ruleModeOf } from '../../src/bot/renderer/src/components/MethodCards';
import { liveNotes, runNotes, runStartMs, runningUnitsKo, unitInfos, type UnitInfo, type UnitKey } from '../../src/bot/shared/methodUnits';
import { botRunningOf, rulePaperModeLine, runningStatusOf, strategyModeKo, strategyModes } from '../../src/bot/shared/strategy';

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
type Ctl = Parameters<typeof unitInfos>[0] & Partial<Pick<import('../../src/bot/shared/control').ControlState, 'offHolds' | 'exitWhenOff'>>;
const runSt = (extra: Record<string, unknown> = {}, lo: Record<string, unknown> | null = { edge: false, vwap: true, vwap_refused: '' }) =>
  ({ running: true, applied_state_known: true, dry_run: false, desired: { dry_run: false }, snapshot: { live_orders: lo }, ...extra }) as never;
const card = (c: Ctl, method: 'rule' | 'edge' | 'vwap', running: boolean | null = c.status ? (c.status as { running?: boolean }).running ?? null : null) => {
  const units = unitInfos(c, running, { dryRun: !!(c.status as { dry_run?: boolean } | undefined)?.dry_run });
  const cm = methodCardMode({ method, units, botRunning: running });
  // (review 4) the card's own path: units + control state -> methodBannerArgs -> methodCardBanner
  const args = methodBannerArgs({ method, units, botRunning: running, control: c as never })!;
  return { cm, units, args, banner: methodCardBanner(args) };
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

// ---- [2026-12-13] Codex / Antigravity review 4 ----
const num = (effective: number, running: number | null = effective) => ({ effective, running, pending: running !== null && running !== effective });
const edgeLim = (o = 50_000, r: number | null = o) => ({ order: num(o, r), positions: num(2), entries: num(3), loss: num(30_000) });
const vwapLim = (o = 50_000, r: number | null = o) => ({ order: num(o, r), positions: num(2), entries: num(3), loss: num(30_000) });
const vwapEx = { tp: num(6), sl: num(3.5), horizon: num(300) };
const holds = (offHolds: string, edge: string, vwap: string) => ({ offHolds: m(offHolds), exitWhenOff: { edge: m(edge), vwap: m(vwap) } });

describe('[2026-12-13] review 4: holdings, limits, running values', () => {
  it('(Codex high 1) the OFF card says what happens to the holdings from METHOD_OFF_HOLDS / *_LIVE_EXIT_WHEN_OFF', () => {
    // (Codex VRM live review 27) the VWAP real exits are told only with its sell mode read (VWAP_AUTO_SELL_MODE all)
    const sellAll = { strategySell: { vwap: { mode: m('all'), scope: null, dayClose: null } } };
    const off = { ...vwapLiveDay, ...sellAll, vwapMode: m('off'), vwapLive: m('false'), status: runSt({}, { edge: false, vwap: false, vwap_refused: 'off' }) };
    expect(card({ ...off, ...holds('true', 'false', 'false') }, 'vwap').banner.sub).toBe('신규 매수도, 보유분 매도도 하지 않음');
    expect(card({ ...off, strategySell: undefined, ...holds('true', 'false', 'true') }, 'vwap').banner.sub).toBe('신규 매수 안 함 · 실전 보유분은 매도 설정대로 (설정 확인 안 됨) · 가상 보유분은 그대로');
    expect(card({ ...off, ...holds('true', 'false', 'true') }, 'vwap').banner.sub).toBe('신규 매수 안 함 · 실전 보유분은 실제 주문으로 청산 · 가상 보유분은 그대로');
    expect(card({ ...off, ...holds('false', 'false', 'false') }, 'vwap').banner.sub).toBe('신규 매수 안 함 · 실전 보유분 매도 안 함 · 가상 보유분은 청산 기준으로 정리');
    // rule: its real holdings follow METHOD_OFF_HOLDS (r003 rule_off_holds)
    const ruleOff = { ...off, ruleBuy: m('false'), rulePaperMode: m('off') };
    expect(card({ ...ruleOff, ...holds('false', 'false', 'false') }, 'rule').banner.sub).toBe('신규 매수 안 함 · 실전 보유분은 실제 주문으로 청산 · 가상 보유분은 청산 기준으로 정리');
    // the running bot's values while it runs (a stored change waits for the restart)
    expect(card({ ...off, offHolds: m('true'), exitWhenOff: { edge: m('false'), vwap: m('false', 'true') } }, 'vwap').banner.sub).toMatch(/^신규 매수 안 함 · 실전 보유분은 실제 주문으로 청산/);
    // a dry-run sends no exit order; not read = nothing claimed
    expect(offHoldingsKo(offHoldings({ ...holds('true', 'true', 'true'), status: runSt({ dry_run: true }) }, 'edge', true))).toBe('신규 매수 안 함 · 실전 보유분 청산 주문 없음 (dry-run) · 가상 보유분은 그대로');
    expect(card(off, 'vwap').banner.sub).toBe('신규 매수 안 함 · 보유분 처리는 확인 안 됨');
    // paper mode: the real holdings' exits go on with real orders when the setting says so
    const paperV = { ...vwapLiveDay, ...sellAll, vwapLive: m('false'), status: runSt({}, { edge: false, vwap: false, vwap_refused: 'off' }) };
    expect(card({ ...paperV, ...holds('true', 'false', 'true') }, 'vwap').banner.sub).toBe('실제 주문 없이 기록만 합니다 · 실전 보유분은 실제 주문으로 청산');
    expect(card({ ...paperV, ...holds('true', 'false', 'false') }, 'vwap').banner.sub).toBe('실제 주문 없이 기록만 합니다');
  });
  it('(Codex medium 2) live_orders.vwap true with the switch keys not reported: live, not unknown', () => {
    const { cm } = card({ ...vwapLiveDay, vwapLive: undefined, status: runSt() } as never, 'vwap');
    expect(cm.mode).toBe('live');
  });
  it('(Codex medium 3) Edge AI real orders also need AUTO_SELL_MODE=all and limits > 0', () => {
    const edgeDay = { ...vwapLiveDay, vwapMode: m('off'), vwapLive: m('false'), edgeLive: m('true'), edgeLiveLimits: edgeLim() };
    const st = { running: false, desired: { dry_run: false } } as never;
    expect(strategyModes({ ...edgeDay, status: st }).edge).toMatchObject({ live: true, paper: false });
    expect(strategyModes({ ...edgeDay, autoSell: m('stop_only'), status: st }).edge).toMatchObject({ live: false, paper: true });
    expect(strategyModes({ ...edgeDay, edgeLiveLimits: edgeLim(0), status: st }).edge).toMatchObject({ live: false, paper: true });
    const blocked = card({ ...edgeDay, autoSell: m('stop_only', null), status: st }, 'edge', false);
    expect(blocked.cm.mode).toBe('paper');
    expect(blocked.banner.sub).toBe('실전 스위치 켜짐 · 자동 매도 방식이 all 이 아님 · 신규 매수는 가상 (실전 보유분은 실제 주문으로 청산)');
    // running: the limit of the run is 0, the stored one fixed -> paper now, live after the restart
    const run = card({ ...edgeDay, edgeLiveLimits: edgeLim(50_000, 0), status: runSt({}, { edge: false, vwap: false, vwap_refused: 'off' }) }, 'edge');
    expect(run.cm).toMatchObject({ mode: 'paper', afterRestart: '실전 매매', liveBlocked: '실전 한도가 0 이하 (실행 중) · 신규 매수는 가상 (실전 보유분은 실제 주문으로 청산)' });
    // the run refused them though its settings allowed them (fills ledger): no paper buy either (r003 Edge paper = log only)
    const refused = card({ ...edgeDay, status: runSt({}, { edge: false, vwap: false, vwap_refused: 'off' }) }, 'edge');
    expect(refused.cm).toMatchObject({ mode: 'live_idle', idleWhy: '봇이 실전 주문을 켜지 않음 (dry-run / 체결 장부 / 설정)' });
  });
  it('(Codex medium 4) a VWAP "config" refusal does not outlive limits the app can read', () => {
    const c = { ...vwapLiveDay, vwapLiveLimits: vwapLim(50_000, 0), vwapExit: vwapEx, status: runSt({}, { edge: false, vwap: false, vwap_refused: 'config' }) };
    const r = card(c, 'vwap');
    expect(r.cm).toMatchObject({ mode: 'paper', afterRestart: '실전 매매' });
    expect(r.cm.liveBlocked).toMatch(/^실전 한도 \/ 청산값이 0 이하 \(실행 중\)/);
    // stopped: the stored limits are fine -> no "last run refused" note; stored limit 0 -> said as the reason
    const stopped = (lim: ReturnType<typeof vwapLim>) => ({ ...vwapLiveDay, vwapLiveLimits: lim, vwapExit: vwapEx,
      status: { running: false, desired: { dry_run: false }, last_run: { live_orders: { vwap: false, vwap_refused: 'config' } } } as never });
    expect(card(stopped(vwapLim(50_000, null)), 'vwap', false).cm).toEqual({ mode: 'live', running: false });
    expect(card(stopped(vwapLim(0, null)), 'vwap', false).banner.sub).toMatch(/^실전 스위치 켜짐 · 실전 한도 \/ 청산값이 0 이하 · 신규 매수는 가상/);
  });
  it('(Codex medium 5) the bot runs with no snapshot and no applied_state_known: nothing is claimed from the stored values', () => {
    const nulls = Object.fromEntries(Object.entries(vwapLiveDay).map(([k, v]) => [k, { ...v, running: null }]));
    const sm = strategyModes({ ...nulls, status: { running: true, dry_run: false } as never } as never);
    expect([sm.rule.live, sm.edge.live, sm.vwap.live]).toEqual([null, null, null]);
    expect(strategyModeKo(sm.vwap)).toBe('확인 안 됨');
  });
  it('(Antigravity 1) the running bot\u2019s 조건값 / 후보 기록만, and a 조건값 change waits for the restart', () => {
    const c = { ...vwapLiveDay, ruleBuy: m('true'), ruleVariant: m('normal', 'extended'), status: runSt() };
    const r = card(c, 'rule');
    expect(r.cm).toMatchObject({ mode: 'live', afterRestart: '실전 매매 · 조건값 Normal' });
    expect(r.banner.sub).toBe('실제 계좌로 주문합니다 · 조건값 Extended · 재시작 후 실전 매매 · 조건값 Normal');
    const lo = card({ ...vwapLiveDay, paperLogOnly: m('false', 'true'), status: runSt() }, 'edge');
    expect(lo.args.paperLogOnly).toBe(true);
    expect(lo.banner.sub).toMatch(/^신호 후보만 기록합니다/);
  });
  it('(Antigravity 2) a dry-run run, the next start real: the idle reason and "신규 진입 없음 · 재시작 대기"', () => {
    const c = { ...vwapLiveDay, ruleBuy: m('true'), status: runSt({ dry_run: true }, { edge: false, vwap: false, vwap_refused: 'dry_run' }) };
    const r = card(c, 'rule');
    expect(r.cm).toMatchObject({ mode: 'live_idle', afterRestart: '실전 매매', idleWhy: '주문 안 함 (dry-run)' });
    expect(r.banner.eyebrow).toBe('규칙 매매 · 신규 진입 없음 · 재시작 대기');
  });
  it('(Antigravity 3) a dry-run before the settings are read: unknown, not "주문 안 함"', () => {
    const sm = strategyModes({ status: { running: false, desired: { dry_run: true } } as never });
    expect(sm.rule).toMatchObject({ live: null });
    expect(sm.rule.dryRun).toBeUndefined();
    expect(sm.vwap.dryRun).toBeUndefined();
  });
});

// ---- [2026-12-13] Codex / Antigravity review 5: the card and the summary (strategyModes) from the same input ----
describe('[2026-12-13] review 5: card and summary agree', () => {
  const both = (c: Ctl, method: 'rule' | 'edge' | 'vwap', running?: boolean | null) => {
    const r = card(c, method, running);
    return { ...r, summary: strategyModeKo(strategyModes(c)[method]) };
  };
  it('(Codex 3) live_orders.edge=true with EDGE_LIVE_ORDERS unreported: live on the card and in the summary, no paper', () => {
    const c = { ...vwapLiveDay, edgeLive: m('true', null), status: runSt({}, { edge: true, vwap: true, vwap_refused: '' }) };
    const r = both(c, 'edge');
    expect(r.cm.mode).toBe('live');
    expect(r.summary).toBe('실제 매매');
    expect(strategyModes(c).edge.paper).toBe(false);
  });
  it('(Codex 4) a running bot that did not report a key the server has: unknown, not the old default', () => {
    const nulls = Object.fromEntries(Object.entries(vwapLiveDay).map(([k, v]) => [k, { ...v, running: null }]));
    const r = both({ ...nulls, status: { running: true, dry_run: false } as never } as never, 'rule');
    expect(r.cm.mode).toBe('unknown');
    expect(r.summary).toBe('확인 안 됨');
    // only the mode reported, RULE_BUY_ENABLED not: not "실전", and a dry-run does not make it "주문 안 함"
    const partial = { ...vwapLiveDay, ruleBuy: m('true', null), status: runSt({ dry_run: true }) };
    expect(strategyModes(partial).rule.live).toBeNull();
    expect(strategyModeKo(strategyModes(partial).rule)).toBe('확인 안 됨');
    // an older server without the key keeps the old default (rule on with the normal mode)
    const old = { ...vwapLiveDay, ruleBuy: undefined, rulePaperMode: undefined, status: runSt() };
    expect(strategyModes(old as never).rule.live).toBe(true);
  });
  it('(Codex 5) a start line of an earlier run does not override this run\u2019s live_orders; liveNotes keeps this run\u2019s lines', () => {
    const c = { ...vwapLiveDay, edgeLive: m('true'), status: runSt({}, { edge: true, vwap: true, vwap_refused: '' }) };
    const units = unitInfos(c, true, { liveNote: { edge: 'off' } });
    expect(units.find((x) => x.key === 'edge_live')).toMatchObject({ entryRunning: true });
    expect(units.find((x) => x.key === 'edge_live')!.stateKo).not.toMatch(/꺼짐/);
    const notes = [{ strategy: 'edge' as const, mode: 'live', kind: 'off', lastTs: 1_000 }];
    expect(liveNotes(notes, 2_000)).toEqual({ edge: 'off' });
    expect(liveNotes(notes, 2_000, 1_500)).toEqual({});
    expect(runStartMs({ running: true, snapshot: { started_at: '2026-12-14T09:00:00' } } as never)).toBe(Date.UTC(2026, 11, 14, 0, 0, 0));
    expect(runStartMs({ running: false } as never)).toBe(0);
  });
  it('(Codex 6) the note under an OFF switch says the next start\u2019s dry-run', () => {
    expect(offHoldNote(offHoldings({ ...holds('true', 'false', 'true'), status: { running: false, desired: { dry_run: true } } as never }, 'vwap', false)))
      .toBe('실전 보유분 청산 주문도 나가지 않습니다 (다음 시작 dry-run).');
    expect(offHoldNote(offHoldings({ ...holds('true', 'false', 'true'), status: { running: false, desired: { dry_run: false } } as never }, 'vwap', false)))
      .toBe('실전 보유분은 봇이 청산 기준으로 매도합니다.');
  });
  it('(Antigravity 1) EDGE_ONLY_MODE / AUTO_SELL_MODE not reported: Edge AI unknown, no refusal claimed', () => {
    const edgeDay = { ...vwapLiveDay, vwapMode: m('off'), vwapLive: m('false'), edgeLive: m('true') };
    const noPaper = { ...edgeDay, paper: m('paper', null), status: runSt({}, { edge: false, vwap: false, vwap_refused: 'off' }) };
    expect(unitInfos(noPaper, true).find((x) => x.key === 'edge_live')!.stateKo).not.toMatch(/봇이 실전 주문을 켜지 않음/);
    const noAuto = { ...edgeDay, autoSell: m('all', null), status: runSt({}, null) };
    expect(strategyModes(noAuto).edge).toMatchObject({ live: null, paper: null });
    expect(both(noAuto, 'edge').cm.mode).not.toBe('paper');
  });
  it('(Antigravity 2) stored switches not known: no unit restart state in the eyebrow', () => {
    const r = card({ ...vwapLiveDay, vwapLive: undefined, status: runSt() } as never, 'vwap');
    expect(r.banner.eyebrow).not.toMatch(/적용 대기|재시작/);
    expect(r.banner.pending).toBe(false);
  });
  it('(Antigravity 3) nothing read yet: the rule summary is 확인 안 됨, not OFF', () => {
    expect(strategyModeKo(strategyModes({ status: { running: false, desired: { dry_run: true } } as never }).rule)).toBe('확인 안 됨');
    expect(strategyModes({ strategy: m('normal'), ruleBuy: m('false', null), rulePaperMode: m('paper'), status: runSt() }).rule.paper).toBeNull();
  });
  it('(Antigravity 4) a fills-ledger refusal does not promise exits of the real holdings', () => {
    const r = card({ ...vwapLiveDay, status: runSt({}, { edge: false, vwap: false, vwap_refused: 'fills_ledger' }) }, 'vwap');
    expect(r.cm.liveBlocked).toMatch(/체결 장부 이상 - 실전 보유분은 봇이 청산하지 못할 수 있음/);
    expect(r.cm.liveBlocked).not.toMatch(/실제 주문으로 청산/);
  });
  it('(Antigravity 5) Edge AI live switch, 후보 기록만, AUTO_SELL_MODE stop_only running / all stored: the block reason on the card', () => {
    const c = { ...vwapLiveDay, vwapMode: m('off'), vwapLive: m('false'), edgeLive: m('true'), paperLogOnly: m('true'), autoSell: m('all', 'stop_only'),
      status: runSt({}, { edge: false, vwap: false, vwap_refused: 'off' }) };
    const r = card(c, 'edge');
    expect(r.cm.mode).toBe('live_idle');
    expect(r.cm.idleWhy).toMatch(/^자동 매도 방식이 all 이 아님 \(실행 중\) · 신규 매수 없음 \(후보 기록만\)/);
  });
});

describe('[2026-12-13] review 6: the run’s own word first', () => {
  it('(Codex 3) VWAP fills-ledger refusal with VWAP_LIVE_ORDERS not reported: the ledger warning, no plain exit line', () => {
    const c = { ...vwapLiveDay, vwapLive: m('true', null), ...holds('true', 'false', 'true'), status: runSt({}, { edge: false, vwap: false, vwap_refused: 'fills_ledger' }) };
    const r = card(c, 'vwap');
    expect(r.cm.mode).toBe('paper');
    expect(r.cm.liveBlocked).toMatch(/체결 장부 이상 - 실전 보유분은 봇이 청산하지 못할 수 있음/);
    expect(r.banner.sub).not.toMatch(/실제 주문으로 청산/);
  });
  it('(Codex 5) live_orders.edge=true with EDGE_ONLY_MODE / TRADING_STRATEGY_MODE not reported: paper settled off, summary live', () => {
    for (const miss of [{ paper: m('paper', null) }, { strategy: m('normal', null) }]) {
      const c = { ...vwapLiveDay, edgeLive: m('true'), ...miss, status: runSt({}, { edge: true, vwap: true, vwap_refused: '' }) };
      const units = unitInfos(c, true);
      expect(units.find((x) => x.key === 'edge_paper')!.entryRunning).toBe(false);
      expect(card(c, 'edge').cm.mode).toBe('live');
      expect(strategyModes(c).edge).toMatchObject({ live: true, paper: false });
      expect(strategyModeKo(strategyModes(c).edge)).toBe('실제 매매');
    }
    // one side still not known: the summary says so, also beside a known real side / a dry-run
    expect(strategyModeKo({ live: true, paper: null, pending: false, fromRunning: true })).toBe('확인 안 됨');
    expect(strategyModeKo({ live: false, paper: null, pending: false, fromRunning: true, dryRun: true })).toBe('확인 안 됨');
    // the real rule buys on: no paper buy whatever RULE_PAPER_MODE (not reported) says
    expect(strategyModes({ strategy: m('normal'), ruleBuy: m('true'), rulePaperMode: m('paper', null), status: runSt() }).rule).toMatchObject({ live: true, paper: false });
  });
  it('(Antigravity 1) real Edge AI orders off by the run, the paper side not known: unknown, not live_idle', () => {
    const c = { ...vwapLiveDay, vwapMode: m('off'), vwapLive: m('false'), edgeLive: m('true'), autoSell: m('all', null),
      status: runSt({}, { edge: false, vwap: false, vwap_refused: 'off' }) };
    const units = unitInfos(c, true);
    expect(units.find((x) => x.key === 'edge_live')!.entryRunning).toBe(false);
    expect(units.find((x) => x.key === 'edge_paper')!.entryRunning).toBeNull();
    expect(card(c, 'edge').cm.mode).toBe('unknown');
    expect(strategyModeKo(strategyModes(c).edge)).toBe('확인 안 됨');
  });
  it('(Codex 4 / Antigravity 3) the views keep this run’s lines only (KST start)', () => {
    const since = runStartMs({ running: true, snapshot: { started_at: '2026-12-14T09:00:00' } } as never);
    const lines = [{ lastTs: since - 1, text: 'old' }, { lastTs: since, text: 'new' }];
    expect(runNotes(lines, since).map((x) => x.text)).toEqual(['new']);
    expect(runNotes(lines, 0).map((x) => x.text)).toEqual(['old', 'new']);
    expect(runNotes(undefined, since)).toEqual([]);
  });
});

describe('[2026-12-13] review 7: what the run said, per method and per 조건값', () => {
  it('(Codex 7th M4) RULE_TRADE_VARIANT alone not reported: the card is live like the summary, 조건값 확인 안 됨', () => {
    const c = { ...vwapLiveDay, ruleBuy: m('true'), ruleVariant: m('normal', null), status: runSt() };
    const r = card(c, 'rule');
    expect(r.cm.mode).toBe('live');
    expect(r.banner.headline).toBe('실전 매매 중');
    expect(r.banner.sub).toMatch(/조건값 확인 안 됨/);
    expect(strategyModeKo(strategyModes(c).rule)).toBe('실제 매매');
    expect(r.units.find((x) => x.key === 'rule_normal')).toMatchObject({ entryRunning: null, methodRunning: true, stateKo: '실행 중 · 조건값 확인 안 됨' });
    // the rule trade off in the run: no 조건값 enters, known without it
    const off = card({ ...vwapLiveDay, ruleVariant: m('normal', null), status: runSt() }, 'rule');
    expect(off.units.filter((x) => x.key.startsWith('rule')).map((x) => x.entryRunning)).toEqual([false, false, false, false]);
  });
  it('(Codex 7th M4 / Antigravity 7th 1) RULE_PAPER_MODE not reported, real rule buys on: paper units settled off, also in a dry-run', () => {
    const live = { ...vwapLiveDay, ruleBuy: m('true'), rulePaperMode: m('paper', null), status: runSt() };
    expect(unitInfos(live, true).filter((x) => x.key.endsWith('_paper') && x.method === 'rule').map((x) => x.entryRunning)).toEqual([false, false]);
    const dry = { ...live, status: runSt({ dry_run: true }) };
    const r = card(dry, 'rule');
    expect(r.cm.mode).toBe('live_idle');
    expect(strategyModeKo(strategyModes(dry).rule)).toBe('주문 안 함 (dry-run)');
  });
  it('(Codex 7th M5) VWAP fills-ledger refusal with VWAP_TRADE_MODE not reported: the ledger warning on an unknown card, no "가상" claim', () => {
    const c = { ...vwapLiveDay, vwapMode: m('paper', null), vwapLive: m('true', null), status: runSt({}, { edge: false, vwap: false, vwap_refused: 'fills_ledger' }) };
    const r = card(c, 'vwap');
    expect(r.cm.mode).toBe('unknown');
    expect(r.banner.headline).toBe('확인 안 됨');
    expect(r.banner.sub).toMatch(/체결 장부 이상 - 실전 보유분은 봇이 청산하지 못할 수 있음/);
    expect(r.banner.sub).toMatch(/신규 가상 매수 여부 확인 안 됨/);
    expect(r.banner.sub).not.toMatch(/신규 매수는 가상/);
  });
  it('(Antigravity 7th 2) the Edge AI-only mode with EDGE_ONLY_MODE not reported: no paper, the summary is not 확인 안 됨', () => {
    const c = { ...vwapLiveDay, strategy: m('edge'), paper: m('paper', null), status: runSt({}, null) };
    expect(strategyModes(c).edge.paper).toBe(false);
    expect(strategyModeKo(strategyModes(c).edge)).not.toBe('확인 안 됨');
  });
  it('(self-check 7) the card follows the summary: the rule trade off with its 조건값 not reported, the Edge AI-only mode', () => {
    const off = { ...vwapLiveDay, ruleVariant: m('normal', null), status: runSt() };
    expect(card(off, 'rule').cm.mode).toBe('off');
    expect(strategyModeKo(strategyModes(off).rule)).toBe('OFF');
    const dry = { ...vwapLiveDay, ruleBuy: m('true'), ruleVariant: m('normal', null), status: runSt({ dry_run: true }, { edge: false, vwap: false, vwap_refused: 'dry_run' }) };
    expect(card(dry, 'rule').cm.mode).toBe('live_idle');
    const eo = { ...vwapLiveDay, strategy: m('edge'), paper: m('paper', null), status: runSt({}, null) };
    expect(card(eo, 'edge').cm.mode).toBe('live');
    expect(strategyModeKo(strategyModes(eo).edge)).toBe('실제 매매');
  });
});

describe('[2026-12-13] review 8: the card, the summary and the totals agree', () => {
  const dryLo = { edge: false, vwap: false, vwap_refused: 'dry_run' };
  it('(Codex 8th M2) a rule dry-run with RULE_TRADE_VARIANT and RULE_PAPER_MODE both not reported: live_idle (dry-run), as the summary', () => {
    const c = { ...vwapLiveDay, ruleBuy: m('true'), ruleVariant: m('normal', null), rulePaperMode: m('paper', null), status: runSt({ dry_run: true }, dryLo) };
    const r = card(c, 'rule');
    expect(r.cm.mode).toBe('live_idle');
    expect(r.banner.sub).toMatch(/주문 안 함 \(dry-run\)/);
    expect(strategyModeKo(strategyModes(c).rule)).toBe('주문 안 함 (dry-run)');
  });
  it('(Antigravity 8th 2) a rule dry-run with RULE_TRADE_VARIANT alone not reported: the banner says dry-run', () => {
    const c = { ...vwapLiveDay, ruleBuy: m('true'), ruleVariant: m('normal', null), status: runSt({ dry_run: true }, dryLo) };
    const r = card(c, 'rule');
    expect(r.cm.mode).toBe('live_idle');
    expect(r.banner.sub).toMatch(/주문 안 함 \(dry-run\)/);
  });
  it('(Codex 8th L2 / Antigravity 8th 4) the Edge AI-only mode in a dry-run with EDGE_ONLY_MODE not reported: live_idle (dry-run)', () => {
    const c = { ...vwapLiveDay, strategy: m('edge'), paper: m('paper', null), status: runSt({ dry_run: true }, null) };
    const r = card(c, 'edge');
    expect(r.cm.mode).toBe('live_idle');
    expect(r.banner.sub).toMatch(/주문 안 함 \(dry-run\)/);
    expect(strategyModeKo(strategyModes(c).edge)).toBe('주문 안 함 (dry-run)');
  });
  it('(Codex 8th L1) the totals count the rule trade running with its 조건값 not reported', () => {
    const c = { ...vwapLiveDay, vwapMode: m('off'), vwapLive: m('false'), ruleBuy: m('true'), ruleVariant: m('normal', null), status: runSt({}, { edge: false, vwap: false, vwap_refused: 'off' }) };
    expect(card(c, 'rule').cm.mode).toBe('live');
    const units = unitInfos(c, true);
    expect(units.filter((u) => u.entryRunning === true).map((u) => u.key)).toEqual(['edge_paper']);   // + the rule trade (조건값 not known)
    expect(runningUnitsKo(units)).toBe('2 / 8 (조건값 확인 안 됨)');
  });
});

describe('[2026-12-13] review 7: the rule paper status while r033 reads its ledger again', () => {
  it('restore_pending', async () => {
    const { parseRulePaperStatus } = await import('../../src/bot/shared/ruleReplay');
    const base = { asof: '2026-12-14T10:05:00', date: '20261214', variant: 'extended', symbols: [] };
    expect(parseRulePaperStatus(JSON.stringify({ ...base, restore_pending: true }))!.restorePending).toBe(true);
    expect(parseRulePaperStatus(JSON.stringify(base))!.restorePending).toBe(false);
  });
});

describe('[2026-12-13] review 9: the rule paper line of the 가상 매매 view', () => {
  const day = { ...vwapLiveDay, rulePaperMode: m('paper') };
  it('(Codex 9th M / Antigravity 9th) a running bot that did not report RULE_PAPER_MODE: 확인 안 됨, not "봇이 실행 중이 아닙니다"', () => {
    const l = rulePaperModeLine({ ...day, rulePaperMode: m('paper', null), status: runSt() });
    expect(l.text).toMatch(/^실행 중인 봇: 규칙 가상 매매 확인 안 됨/);
    expect(l.text).toMatch(/저장된 설정: 켜짐/);
    expect(l.on).toBe(false);
  });
  it('stopped only when the status says so; no status (an older server) and no running value = as before', () => {
    expect(rulePaperModeLine({ ...day, status: { ...(runSt() as object), running: false } as never }).text).toBe('봇이 실행 중이 아닙니다 · 저장된 설정: 켜짐');
    // (Antigravity 10th re-review) no status and no running value at all: not running; with other running values: see review 10
    const none = Object.fromEntries(Object.entries(day).map(([k, v]) => [k, { ...(v as object), running: null, pending: false }]));
    expect(rulePaperModeLine(none as never).text).toBe('봇이 실행 중이 아닙니다 · 저장된 설정: 켜짐');
  });
  it('(Antigravity 9th M) the Edge AI-only mode: rule paper off (r033 runs no rule paper book), the badge not lit', () => {
    const l = rulePaperModeLine({ ...day, strategy: m('edge'), status: runSt() });
    expect(l).toEqual({ text: '실행 중인 봇: Edge AI 단독 모드 - 규칙 가상 매매 꺼짐 (규칙 가상 장부를 돌리지 않음)', on: false });
    expect(strategyModes({ ...day, strategy: m('edge'), status: runSt() }).rule.paper).toBe(false);
    const stopped = rulePaperModeLine({ ...day, strategy: m('edge'), status: { ...(runSt() as object), running: false } as never });
    expect(stopped.text).toMatch(/Edge AI 단독 모드라 규칙 가상 매매는 돌지 않음/);
  });
  it('paper on: 진행 중 (lit); the real rule buys on: close only (not lit); dry-run says so', () => {
    expect(rulePaperModeLine({ ...day, status: runSt() })).toEqual({ text: '실행 중인 봇: 가상 매매 진행 중 (주문 없음)', on: true });
    const live = rulePaperModeLine({ ...day, ruleBuy: m('true'), status: runSt() });
    expect(live).toEqual({ text: '실행 중인 봇: 규칙 실제 매매 중 - 신규 가상 매수 없음, 오늘 열린 가상 보유만 청산', on: false });
    expect(rulePaperModeLine({ ...day, ruleBuy: m('true'), status: runSt({ dry_run: true }) }).text).toMatch(/dry-run, 주문 안 함/);
    expect(rulePaperModeLine({ ...day, rulePaperMode: m('off'), status: runSt() })).toEqual({ text: '실행 중인 봇: 규칙 가상 매매 꺼짐', on: false });
    expect(rulePaperModeLine({ ...day, ruleBuy: m('true', null), status: runSt() }).text).toMatch(/신규 가상 매수 여부 확인 안 됨/);
    expect(rulePaperModeLine({ ...day, rulePaperMode: undefined } as never).text).toMatch(/서버 코드 갱신 필요/);
  });
});

describe('[2026-12-13] review 10: the rule paper line agrees with the summary', () => {
  const day = { ...vwapLiveDay, rulePaperMode: m('paper') };
  it('(Codex 10th M1 / Antigravity 10th 2) the first seconds after a start (applied_state_known false): 확인 안 됨, not the last run off / edge', () => {
    for (const c of [{ ...day, rulePaperMode: m('paper', 'off') }, { ...day, strategy: m('normal', 'edge') }]) {
      const l = rulePaperModeLine({ ...c, status: runSt({ applied_state_known: false, snapshot: null }) });
      expect(l.text).toBe('실행 중인 봇: 규칙 가상 매매 확인 안 됨 (실행 중인 봇의 설정 확인 전) · 저장된 설정: 켜짐');
      expect(l.on).toBe(false);
    }
  });
  it('(Codex 10th M2) the running Edge AI-only mode is settled before RULE_PAPER_MODE (also unreported, also a dry-run)', () => {
    for (const st of [runSt({}, null), runSt({ dry_run: true }, null)]) {
      const c = { ...day, strategy: m('edge'), rulePaperMode: m('paper', null), status: st };
      expect(rulePaperModeLine(c)).toEqual({ text: '실행 중인 봇: Edge AI 단독 모드 - 규칙 가상 매매 꺼짐 (규칙 가상 장부를 돌리지 않음)', on: false });
      expect(strategyModes(c).rule.paper).toBe(false);
    }
  });
  it('(Codex 10th L1 / Antigravity 10th 1) an older server without status: running when it reported running values, edge only from the running value', () => {
    const unrep = rulePaperModeLine({ ...day, rulePaperMode: m('paper', null) });
    expect(unrep.text).toMatch(/^실행 중인 봇: 규칙 가상 매매 확인 안 됨 \(실행값 미보고\)/);
    expect(strategyModeKo(strategyModes({ ...day, rulePaperMode: m('paper', null) }).rule)).toBe('확인 안 됨');
    const c = { ...day, strategy: m('edge', null) };
    // (Codex 11th re-review) whether the rule paper book runs at all is not known: not '가상 매매 켜짐'
    expect(rulePaperModeLine(c).text).toBe('실행 중인 봇: 규칙 가상 매매 확인 안 됨 (매매 방식 확인 전) · 저장된 설정: 켜짐 (Edge AI 단독 모드라 규칙 가상 매매는 돌지 않음)');
    expect(strategyModes(c).rule.paper).toBeNull();
  });
  it('(Antigravity 10th 3) the unknown key is named: the trading method vs the real rule buys', () => {
    expect(rulePaperModeLine({ ...day, strategy: m('normal', null), status: runSt() }).text).toMatch(/^실행 중인 봇: 규칙 가상 매매 확인 안 됨 \(매매 방식 확인 전\)/);
    expect(rulePaperModeLine({ ...day, ruleBuy: m('false', null), status: runSt() }).text).toMatch(/\(규칙 실전 매매 설정 확인 전\)$/);
  });
});

describe('[2026-12-13] review 11: the rule paper line - the trading method first', () => {
  const day = { ...vwapLiveDay, rulePaperMode: m('paper') };
  it('(Codex 11th M) the running trading method not known: the rule paper book itself not known (also with the real rule buys off)', () => {
    const c = { ...day, strategy: m('normal', null), ruleBuy: m('false'), status: runSt() };
    expect(rulePaperModeLine(c)).toEqual({ text: '실행 중인 봇: 규칙 가상 매매 확인 안 됨 (매매 방식 확인 전) · 저장된 설정: 켜짐', on: false });
    expect(strategyModeKo(strategyModes(c).rule)).toBe('확인 안 됨');
  });
  it('(Codex 11th L1) a server without RULE_PAPER_MODE running the Edge AI-only mode: off (the summary says OFF), not "update the server"', () => {
    const c = { ...day, strategy: m('edge'), rulePaperMode: undefined, status: runSt({}, null) };
    expect(rulePaperModeLine(c).text).toBe('실행 중인 봇: Edge AI 단독 모드 - 규칙 가상 매매 꺼짐 (규칙 가상 장부를 돌리지 않음)');
    expect(strategyModeKo(strategyModes(c).rule)).toBe('OFF');
    // stopped / the first seconds: the key is still missing
    expect(rulePaperModeLine({ ...c, status: { ...(runSt() as object), running: false } as never }).text).toMatch(/서버 코드 갱신 필요/);
    expect(rulePaperModeLine({ ...c, status: runSt({ applied_state_known: false, snapshot: null }) }).text).toMatch(/서버 코드 갱신 필요/);
  });
  it('(Antigravity 11th 3) a status without its running field: running when running values were reported, as strategyModes', () => {
    const c = { ...day, rulePaperMode: m('paper', null), status: {} as never };
    expect(rulePaperModeLine(c).text).toMatch(/^실행 중인 봇: 규칙 가상 매매 확인 안 됨 \(실행값 미보고\)/);
    expect(strategyModeKo(strategyModes(c).rule)).toBe('확인 안 됨');
  });
});

describe('[2026-12-13] review 12: a status without its running field is read as the running bot', () => {
  const day = { ...vwapLiveDay, rulePaperMode: m('paper') };
  it('(Codex 12th M) its snapshot not there yet (applied_state_known false): 확인 안 됨, not the last run’s 가상 매매 진행 중', () => {
    const c = { ...day, status: { applied_state_known: false } as never };
    expect(rulePaperModeLine(c)).toEqual({ text: '실행 중인 봇: 규칙 가상 매매 확인 안 됨 (실행 중인 봇의 설정 확인 전) · 저장된 설정: 켜짐', on: false });
    expect(runningStatusOf(c)).toEqual({ anyRun: true, snapRun: true, mayRun: true });
    expect(strategyModeKo(strategyModes(c).rule)).toBe('확인 안 됨');
  });
  it('(Codex 12th L1) its dry-run: 주문 안 함 (dry-run) on the line and in the summary, not the next start’s setting', () => {
    const c = { ...day, ruleBuy: m('true'), status: { dry_run: true } as never };
    expect(rulePaperModeLine(c).text).toBe('실행 중인 봇: 규칙 실전 매매 켜짐 (dry-run, 주문 안 함) - 신규 가상 매수 없음, 오늘 열린 가상 보유만 청산');
    expect(strategyModes(c).rule).toMatchObject({ live: false, paper: false, dryRun: true });
  });
  it('the readings: stopped / running / no status', () => {
    expect(runningStatusOf({ ...day, status: { running: false } as never })).toEqual({ anyRun: true, snapRun: false, mayRun: false });
    expect(runningStatusOf({ ...day, status: { running: true } as never })).toEqual({ anyRun: true, snapRun: true, mayRun: true });
    expect(runningStatusOf(day)).toEqual({ anyRun: true, snapRun: false, mayRun: true });
  });
});

describe('[2026-12-13] review 13: the cards, the timeline and the summary read the bot the same way (A plan)', () => {
  const day = { ...vwapLiveDay, rulePaperMode: m('paper') };
  it('botRunningOf: running / stopped / not known', () => {
    expect(botRunningOf({ ...day, status: { running: true } as never })).toBe(true);
    expect(botRunningOf({ ...day, status: { running: false } as never })).toBe(false);
    expect(botRunningOf({ ...day, status: {} as never })).toBe(true);           // a status without running, running values reported
    const none = Object.fromEntries(Object.entries(day).map(([k, v]) => [k, { ...(v as object), running: null, pending: false }]));
    expect(botRunningOf({ ...(none as object), status: {} } as never)).toBeNull();   // a status that says nothing
    expect(botRunningOf(day)).toBeNull();                                          // no status yet
  });
  it('(Codex 13th M1) a status without running in a dry-run: the card says dry-run as the summary (was botoff)', () => {
    const c = { ...day, ruleBuy: m('true'), status: { dry_run: true } as never };
    const r = card(c, 'rule', botRunningOf(c));
    expect(r.units.some((u) => u.state === 'botoff')).toBe(false);
    expect(r.cm.mode).toBe('live_idle');
    expect(r.banner.sub).toMatch(/주문 안 함 \(dry-run\)/);
    expect(strategyModeKo(strategyModes(c).rule)).toBe('주문 안 함 (dry-run)');
  });
  it('(Codex 13th M2) an unreported VWAP limit is not known with and without the running field; the run’s live_orders still wins', () => {
    const base = { ...vwapLiveDay, vwapLiveLimits: vwapLim(50_000, null), vwapExit: vwapEx };
    const ko = (st: object) => strategyModeKo(strategyModes({ ...base, status: st as never }).vwap);
    expect(ko({})).toBe('확인 안 됨');
    expect(ko({ running: true })).toBe('확인 안 됨');
    const lo = { snapshot: { live_orders: { edge: false, vwap: true, vwap_refused: '' } } };
    expect(ko(lo)).toBe(ko({ running: true, ...lo }));
    expect(ko(lo)).toMatch(/실제/);
  });
});

describe('[2026-12-15] optionLockNotes', () => {
  const sellLock = (x: UnitInfo) => (x.mode === 'live' && x.switchOn === false ? '자동 매도를 전체 자동으로 설정해야 합니다' : '');
  it('VWAP on paper with AUTO_SELL_MODE off: 실전 says why', () => {
    const t = [u('vwap_paper', true), u('vwap_live', false)];
    expect(optionLockNotes({ method: 'vwap', ruleMode: null, ruleLive: t[0], pick: 0, targets: t, modeLock: sellLock })).toEqual(['실전 선택 불가 · 자동 매도를 전체 자동으로 설정해야 합니다']);
  });
  it('nothing when no option is locked, and never for the picked one', () => {
    const t = [u('edge_paper', true), u('edge_live', false)];
    expect(optionLockNotes({ method: 'edge', ruleMode: null, ruleLive: t[0], pick: 0, targets: t, modeLock: () => '' })).toEqual([]);
    const live = [u('edge_paper', false), u('edge_live', true)];
    expect(optionLockNotes({ method: 'edge', ruleMode: null, ruleLive: live[0], pick: 1, targets: live, modeLock: (x) => (x.mode === 'live' ? 'x' : '') })).toEqual([]);
  });
  it('rule card: the 매매 pair and the 조건값 pair, same reason once', () => {
    const rp = u('rule_normal_paper', true);
    const rl = u('rule_normal', false);
    const lock = () => '서버가 이 설정을 모릅니다';
    const notes = optionLockNotes({ method: 'rule', ruleMode: 'paper', rulePaper: rp, ruleLive: rl, pick: 0, targets: [rp, u('rule_ext_paper', false)], modeLock: lock });
    expect(notes).toEqual(['실전 선택 불가 · 서버가 이 설정을 모릅니다', 'Extended 선택 불가 · 서버가 이 설정을 모릅니다']);
  });
});
