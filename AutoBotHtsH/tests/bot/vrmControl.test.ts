// [2026-12-20] 제어 탭 VWAP 회복 모멘텀 카드: server values -> state, input checks, the r016 set changes
import { describe, expect, it, vi } from 'vitest';
import { parseVrm, VRM_ALL_KEYS, VRM_FIELDS, vrmBadge, vrmBoard, vrmLiveWarning1, vrmLeaveLiveNote, vrmLiveSet, vrmOffNote, vrmDetailTag, vrmPendingNote, vrmChanges, vrmError, vrmInput, vrmPendingFields, vrmRefusedKo, vwapRealHoldingsKo, VRM_VWAP_EXIT_NOTE, VRM_ON_WARNING, vrmSame, vrmShow, vrmSwitchChanges, vrmTime, vwapExitClause, vwapPaperHoldingsKo, vwapLiveOnHoldingsKo, vwapPaperOnKo, type VrmField } from '../../src/bot/shared/vrm';
import { stageRowOf, stageResult } from '../../src/bot/shared/strategyEvents';
import { evalRowFields } from '../../src/bot/shared/sideTimeline';
import { PAPER_STAGE_KO } from '../../src/bot/shared/paper';
import { methodBannerArgs, offHoldNote, offHoldings, offHoldingsKo } from '../../src/bot/renderer/src/components/MethodCards';
import { runVrmWrite, vrmWriteBusy } from '../../src/bot/renderer/src/components/VrmBoardCard';

const v = (effective: unknown, running: unknown = null, pending = false) => ({ base: effective, effective, running, pending });
const server = {
  values: {
    VRM_ENABLED: v(false),
    VRM_VWAP_GAP_MIN: v(-0.15),
    VRM_VWAP_GAP_MAX: v(1.5),
    VRM_RSI_MIN: v(55.0),
    VRM_RSI_MAX: v(75.0),
    VRM_START: v('0905'),
    VRM_END: v('1430', '1430'),
    VRM_COOLDOWN_MIN: v(30),
    VRM_MAX_BUYS_PER_SYMBOL: v(2),
    VRM_BAR_STALE_SECONDS: v(90),
  },
};
const valsOf = (o: Partial<Record<VrmField, string>>) => {
  const base: Record<VrmField, string> = { gapMin: '-0.15', gapMax: '1.5', rsiMin: '55', rsiMax: '75', start: '09:05', end: '14:30', cooldown: '30', maxBuys: '2', stale: '90', spreadMax: '0', wickMax: '0' };
  const t = { ...base, ...o };
  return Object.fromEntries(VRM_FIELDS.map((f) => [f, vrmInput(f, t[f])])) as Record<VrmField, number | string | null>;
};

describe('VWAP 회복 모멘텀 control card', () => {
  it('reads the server values; an older server without the keys -> null', () => {
    const st = parseVrm(server)!;
    expect(st.enabled).toEqual({ effective: false, running: null, pending: false });
    expect(st.fields.end).toEqual({ effective: '1430', running: '1430', pending: false });
    expect(st.fields.rsiMin.effective).toBe('55');
    expect(parseVrm({ values: { VWAP_TRADE_MODE: v('paper') } })).toBeNull();
  });
  it('checks the inputs like the server', () => {
    expect(vrmTime('9:05')).toBe('0905');
    expect(vrmInput('start', '08:59')).toBeNull();
    expect(vrmInput('end', '1430')).toBe('1430');
    expect(vrmInput('maxBuys', '2.5')).toBeNull();
    expect(vrmInput('gapMin', '-0.2')).toBe(-0.2);
    expect(vrmInput('rsiMax', '101')).toBeNull();
    expect(vrmError(valsOf({ rsiMin: '80' }))).toBe('RSI 하한이 상한보다 큽니다');
    expect(vrmError(valsOf({ start: '14:30' }))).toBe('매수 시작이 끝보다 늦거나 같습니다');
    expect(vrmError(valsOf({ stale: 'x' }))).toBe('봉 지연 허용 값 확인');
    expect(vrmError(valsOf({}))).toBeNull();
  });
  it('sends only what changed', () => {
    const st = parseVrm(server)!;
    expect(vrmChanges(st, valsOf({}))).toEqual({});
    expect(vrmChanges(st, valsOf({ rsiMin: '50', end: '14:00' }))).toEqual({ VRM_RSI_MIN: 50, VRM_END: '1400' });
    expect(vrmShow('gapMax', '1.5')).toBe('+1.5%');
    expect(vrmShow('start', '0905')).toBe('09:05');
  });
  it('(Codex card review 1) an int HHMM 905 is "0905": no false change, no false restart badge', () => {
    const st = parseVrm({ values: { ...server.values, VRM_START: v(905, '0905') } })!;
    expect(st.fields.start).toEqual({ effective: '0905', running: '0905', pending: false });
    expect(vrmChanges(st, valsOf({}))).toEqual({});
    expect(vrmPendingFields(st)).toEqual([]);
  });
  it('(Codex card review 1) pending counts even when the running value is unknown', () => {
    const st = parseVrm({ values: { ...server.values, VRM_RSI_MIN: v(50, null, true), VRM_RSI_MAX: v(75.0, 75) } })!;
    expect(vrmPendingFields(st)).toEqual(['rsiMin']);
    expect(vrmSame('rsiMax', '75', '75.0')).toBe(true);
    expect(vrmSame('start', '09:05', '0905')).toBe(true);
    expect(vrmSame('cooldown', '', '0')).toBe(false);
  });
  it('[2026-12-25] VRM E7 caps: an older server without the keys reads them as 0 (off), a newer one by value', () => {
    const old = parseVrm(server)!;
    expect(old.fields.spreadMax).toEqual({ effective: '0', running: null, pending: false, absent: true });
    expect(vrmChanges(old, valsOf({ spreadMax: '0.2' }))).toEqual({}); // (agy P3) never sent to an older server
    const st = parseVrm({ values: { ...server.values, VRM_MAX_SPREAD_PCT: v(0.15, 0.15), VRM_MAX_UPPER_WICK: v(0.35, null, true) } })!;
    expect(st.fields.spreadMax.effective).toBe('0.15');
    expect(vrmPendingFields(st)).toEqual(['wickMax']);
    expect(vrmChanges(st, valsOf({ spreadMax: '0.15', wickMax: '0.2' }))).toEqual({ VRM_MAX_UPPER_WICK: 0.2 });
    expect(vrmInput('spreadMax', '5.1')).toBeNull();
    expect(vrmInput('wickMax', '1.2')).toBeNull();
    expect(vrmShow('spreadMax', '0.15')).toBe('0.15%');
    expect(VRM_ALL_KEYS).toContain('VRM_MAX_SPREAD_PCT');
    expect(PAPER_STAGE_KO.wide_spread).toBeTruthy();
    expect(stageRowOf('vrm', { stage: 'upper_wick' })).toBe('quality');
    expect(stageRowOf('vrm', { stage: 'no_quote' })).toBe('quality');
  });
  it('(Codex card review 2) a tiny server number in e-notation reads back as valid', () => {
    expect(vrmInput('gapMin', '1e-7')).toBe(1e-7);
    expect(vrmInput('gapMin', '1e-7x')).toBeNull();
  });
  // ---- [2026-12-20] the board card (자동매매 / 가상 · 실전) ----
  const withSw = (en: unknown, enRun: unknown, mode: unknown, modeRun: unknown) =>
    parseVrm({ values: { ...server.values, VRM_ENABLED: v(en, enRun), VRM_MODE: v(mode, modeRun) } })!;
  it('reads VRM_MODE (missing / unknown = paper) and asks the server for it', () => {
    expect(VRM_ALL_KEYS).toContain('VRM_MODE');
    expect(parseVrm(server)!.mode).toEqual({ effective: 'paper', running: null, pending: false, invalid: false });
    expect(withSw(true, true, 'live', 'live').mode).toEqual({ effective: 'live', running: 'live', pending: false, invalid: false });
    expect(withSw(true, true, 'bogus', null).mode.effective).toBe('paper');
    // (Codex live review 5) 'LIVE' / ' live ' buy nothing on the server (exact strings): not shown as paper
    for (const odd of ['LIVE', ' live ', 'bogus', null]) {   // (Codex live review 6) a sent null too
      const st = withSw(true, null, odd, null);
      expect(st.mode.invalid).toBe(true);
      const b = vrmBoard(st, false);
      expect([b.run, b.tone]).toEqual(['unknown', 'off']);
      expect(b.sub).toContain('VRM_MODE 값 오류');
      expect(vrmLiveSet(st, false)).toBe(false);
    }
    expect(vrmBoard(withSw(false, null, 'LIVE', null), false).run).toBe('off');     // off is off
    // (Codex live review 9) the run's own report (live_orders.vrm true) wins over stale / missing running settings
    expect(vrmBoard(withSw(true, null, 'live', null), true, { vrm: true }).run).toBe('live');
    expect(vrmBoard(withSw(true, false, 'live', 'paper'), true, { vrm: true }).run).toBe('live');
    // (Codex live review 7) running paper, stored an invalid mode: the restart note says so (not "가상 매매")
    const rb = vrmBoard(withSw(true, true, 'LIVE', 'paper'), true);
    expect([rb.run, rb.pending]).toEqual(['paper', true]);
    expect(rb.sub).toContain('재시작 후 VRM_MODE 값 오류');
  });
  it('board banner: stopped = the stored switches, running = the running bot, restart pending told', () => {
    let b = vrmBoard(withSw(false, null, 'paper', null), false);
    expect([b.tone, b.headline, b.on, b.pending]).toEqual(['off', '꺼짐', false, false]);
    expect(b.eyebrow).toBe('VRM 매매 · 봇 꺼짐 · 설정 OFF');
    b = vrmBoard(withSw(true, null, 'live', null), false);
    expect([b.tone, b.headline]).toEqual(['live', '실전 매매']);
    b = vrmBoard(withSw(true, true, 'paper', 'paper'), true);
    expect([b.tone, b.headline, b.pending]).toEqual(['paper', '가상 매매 중', false]);
    b = vrmBoard(withSw(true, true, 'live', 'paper'), true);                     // stored live, the bot runs paper
    expect([b.tone, b.pending]).toEqual(['paper', true]);
    expect(b.sub).toContain('재시작 후 실전 매매');
    expect(b.eyebrow).toContain('재시작 대기');
    // (Codex live review 1) 실전 only when the run said so; not said = not known, a runner failure told
    expect(vrmBoard(withSw(true, true, 'live', 'live'), true, { vrm: true }).run).toBe('live');
    expect(vrmBoard(withSw(true, true, 'live', 'live'), true, {}).run).toBe('unknown');
    expect(vrmBoard(withSw(true, true, 'paper', null), true, {}).run).toBe('unknown');        // (Codex live review 2) not paper
    expect(vrmBoard(withSw(true, true, 'paper', null), true, { vrm: true }).run).toBe('live');  // the run's own word wins
    expect(vrmBoard(withSw(true, true, 'live', 'live'), true, { vrm: false, vrm_refused: 'runner' }).sub).toContain('러너 시작 실패');
    b = vrmBoard(withSw(true, true, 'live', 'live'), true, { vrm: false, vrm_refused: 'dry_run' });
    expect([b.run, b.tone, b.pending]).toEqual(['live_refused', 'live', false]);
    expect(b.sub).toContain('dry-run');
    // (Codex VRM live review 32) a dry-run run sends no real exit either: no sell warning, holdings managed by hand
    expect(b.sub).not.toContain('실제 매도 주문이 나갈 수 있음');
    expect(b.sub).toContain('청산 주문 모두 없음');
    // (Codex VRM live review 33) dry-run + a config refusal (stop_only): r003 reports config, the run's dry_run still wins
    const dc = vrmBoard(withSw(true, true, 'live', 'live'), true, { vrm: false, vrm_refused: 'config' }, true, 'stop_only');
    expect(dc.sub).toContain('청산 주문 모두 없음');
    expect(dc.sub).not.toContain('실제 매도 주문이 나갈 수 있음');
    expect(vrmBoard(withSw(true, true, 'live', 'live'), true, { vrm: false, vrm_refused: 'config' }, false, 'stop_only').sub).toContain('실제 매도 주문이 나갈 수 있음');
    b = vrmBoard(withSw(true, null, 'paper', null), true);                       // a bot started before the keys existed
    expect(b.run).toBe('unknown');
    expect(vrmBoard(withSw(true, null, 'paper', null), null).run).toBe('loading');
    b = vrmBoard(withSw(true, null, 'live', null), false, { vrm: false, vrm_refused: 'fills_ledger' });
    expect(b.sub).toContain('지난 실행에서 실전 신규 매수가 켜지지 않음');
  });
  it('board switches -> the r016 set changes', () => {
    expect(vrmSwitchChanges('off')).toEqual({ VRM_ENABLED: false, VRM_MODE: 'paper' });   // (Codex live review 2)
    expect(vrmSwitchChanges('paper')).toEqual({ VRM_ENABLED: true, VRM_MODE: 'paper' });
    expect(vrmSwitchChanges('live')).toEqual({ VRM_ENABLED: true, VRM_MODE: 'live' });
  });
  it('timeline: the live stages have their rows, the order / signal count as passed', () => {
    expect(stageRowOf('vrm', { stage: 'live_ordered' })).toBe('order');
    expect(stageRowOf('vrm', { stage: 'live_signal' })).toBe('signal');
    expect(stageRowOf('vrm', { stage: 'live_refused' })).toBe('live');
    expect(stageResult('live')).toBe('fail');
    expect(stageRowOf('vrm', { stage: 'live_unknown' })).toBe('unknown');     // (Codex live review 3) its own row, not a ✕
    expect(stageResult('unknown')).toBe('info');
    expect(PAPER_STAGE_KO.live_unknown).toContain('응답 불명');
    expect(vrmRefusedKo('record')).toContain('신호 / 거래 기록');
    // (Codex VRM live review 19) the live confirm never promises exit orders for a dry-run start
    expect(vrmLiveWarning1(false)).toContain('봇이 실제 주문으로 청산 기준에 따라 매도합니다');
    // (Codex VRM live review 21) the board of a stopped bot whose next start is a dry-run never says it orders
    const dryB = vrmBoard(withSw(true, null, 'live', null), false, null, true);
    expect(dryB.run).toBe('live_refused');
    expect(dryB.sub).toContain('dry-run');
    expect(dryB.sub).not.toContain('실제 계좌로 주문합니다');
    expect(vrmBoard(withSw(true, null, 'live', null), false, null, false).run).toBe('live');
    expect(vrmLiveWarning1(true)).toContain('dry-run');
    expect(vrmLiveWarning1(true)).not.toContain('청산 기준으로 매도합니다');
    expect(vrmLiveWarning1(true)).not.toContain('바꿉니다 - 실제 계좌로 매수 주문이 나갑니다');   // (Codex 20)
    expect(vrmLiveWarning1(true).split('\n')[0]).toContain('dry-run 이 아닌 실행부터');
    // (Codex VRM live review 15) a record stop may follow real orders: never "not enabled"
    const rec = vrmBoard(withSw(true, true, 'live', 'live'), true, { vrm: false, vrm_refused: 'record' }).sub;
    expect(rec).toContain('실전 주문 / 보유가 있을 수 있음');
    expect(rec).not.toContain('켜지 않음');
    const recLast = vrmBoard(withSw(true, null, 'live', null), false, { vrm: false, vrm_refused: 'record' }).sub;
    expect(recLast).toContain('실전 주문이 있을 수 있음');
    expect(recLast).not.toContain('켜지지 않음');
    expect(stageRowOf('vwap', { stage: 'live_ordered' })).toBe('data');               // the other methods unchanged
    const f = evalRowFields({ t: '', ts: 0, code: '005930', mode: 'live', stage: 'live_refused', extra: { why: 'VWAP 실전 한도 / 상태: DAILY_LOSS' } } as never);
    expect(f.ok).toBe(false);
    expect(f.rows).toContainEqual(['실전', 'VWAP 실전 한도 / 상태: DAILY_LOSS']);
    expect(evalRowFields({ t: '', ts: 0, code: '005930', mode: 'live', stage: 'live_ordered', extra: {} } as never).ok).toBe(true);
    const u = evalRowFields({ t: '', ts: 0, code: '005930', mode: 'live', stage: 'live_unknown', extra: {} } as never);
    expect([u.ok, u.warn]).toEqual([false, true]);                // (Codex live review 8) neither ✓ nor ✕
    expect(f.warn).toBe(false);
  });
  it('(Codex VRM live review 26) a stopped bot with VRM live stored and the VWAP sell mode off / stop_only: no real order is told', () => {
    const st = withSw(true, null, 'live', null);
    for (const [sm, ko] of [['off', '끔'], ['stop_only', '손절만']] as const) {
      const b = vrmBoard(st, false, null, false, sm);
      expect(b.run).toBe('live_refused');
      expect(b.sub).toContain(`VWAP 자동 매도가 '${ko}'`);
      expect(b.sub).toContain('실전 신규 매수 안 함');
      expect(b.sub).not.toContain('실제 계좌로 주문합니다');
    }
    expect(vrmBoard(st, false, null, false, 'all').run).toBe('live');
    expect(vrmBoard(st, false, null, false, null).run).toBe('live');               // not read: nothing claimed
    expect(vrmBoard(withSw(true, null, 'paper', null), false, null, false, 'off').run).toBe('paper');
  });
  it('(Codex VRM live review 26) VRM live keeps the VWAP live book exits - told by the VWAP sell mode', () => {
    const sell = (m: string) => ({ vwap: { mode: { effective: m, running: m }, scope: null, dayClose: null } });
    const base = { offHolds: { effective: 'false', running: 'false' }, exitWhenOff: { vwap: { effective: 'false', running: 'false' } }, status: null, vrm: withSw(true, null, 'live', null) };
    const off = offHoldings({ ...base, strategySell: sell('off') } as never, 'vwap', false);
    expect(off.realExit).toBe(true);
    expect(offHoldingsKo(off)).toContain('실전 보유분 매도 안 함 (매도 설정 끔)');
    expect(offHoldNote(off, 'vwap')).toContain('봇이 팔지 않습니다');
    const so = offHoldings({ ...base, strategySell: sell('stop_only') } as never, 'vwap', false);
    expect(offHoldingsKo(so)).toContain('순손실 손절만');
    expect(offHoldNote(so, 'vwap')).toContain('순손실 손절만');
    expect(offHoldNote(so, 'vwap')).not.toContain('청산 기준으로 매도');
    const all = offHoldings({ ...base, strategySell: sell('all') } as never, 'vwap', false);
    expect(offHoldingsKo(all)).toContain('실전 보유분은 실제 주문으로 청산');
    expect(offHoldNote(all, 'vwap')).toBe('실전 보유분은 봇이 청산 기준으로 매도합니다.');
    // the paper banner's note (methodBannerArgs paperNote) follows the same sell mode
    const u = (key: string, switchOn: boolean) => ({ key, method: 'vwap', mode: key.endsWith('live') ? 'live' : 'paper', switchOn, locked: '', entryStored: null, entryRunning: null, state: 'stop', stateKo: '' });
    const units = [u('vwap_paper', true), u('vwap_live', false)] as never;
    const args = (m: string) => methodBannerArgs({ method: 'vwap', units, botRunning: false, control: { ...base, paperLogOnly: undefined, strategySell: sell(m) } as never });
    expect(args('off')?.paperNote).toBe(' · 실전 보유분 매도 안 함 (매도 설정 끔)');
    expect(args('stop_only')?.paperNote).toBe(' · 실전 보유분은 순손실 손절만 실제 주문');
    expect(args('all')?.paperNote).toBe(' · 실전 보유분은 실제 주문으로 청산');
    // (Codex VRM live review 27) the sell mode not read: no banner promises the real exits
    const unread = offHoldings({ ...base, strategySell: undefined } as never, 'vwap', false);
    expect(unread.sellMode).toBeNull();
    expect(offHoldingsKo(unread)).toContain('설정 확인 안 됨');
    expect(offHoldingsKo(unread)).not.toContain('실제 주문으로 청산');
    expect(offHoldNote(unread, 'vwap')).toBe(`실전 보유분은 ${vwapExitClause(null)}`);
    expect(offHoldNote(unread, 'vwap')).not.toContain('청산 기준으로 매도합니다');
    const nullArgs = methodBannerArgs({ method: 'vwap', units, botRunning: false, control: { ...base, paperLogOnly: undefined, strategySell: undefined } as never });
    expect(nullArgs?.paperNote).toBe(' · 실전 보유분은 매도 설정대로 (설정 확인 안 됨)');
    expect(nullArgs?.offSub).not.toContain('실제 주문으로 청산');
  });
  it('(Codex VRM live review 27) stopped, VRM live stored, the VWAP sell mode not read: the real orders are not promised', () => {
    const st = withSw(true, null, 'live', null);
    const b = vrmBoard(st, false, null, false, null);
    expect(b.run).toBe('live');                                                 // the stored choice stays shown
    expect(b.sub).not.toContain('실제 계좌로 주문합니다');
    expect(b.sub).toContain('확인 안 됨');
    // (Codex VRM live review 29) a stopped bot never promises the real orders: the conditions r003 checks at the start
    expect(vrmBoard(st, false, null, false, 'all').sub).not.toContain('실제 계좌로 주문합니다');
    expect(vrmBoard(st, false, null, false, 'all').sub).toContain('오늘 기록 실패 중단 없음');
    // a running bot that reported its real orders on: the run's own state, not the stored sell mode
    expect(vrmBoard(withSw(true, true, 'live', 'live'), true, { vrm: true } as never, false, null).sub).toContain('실제 계좌로 주문합니다');
  });
  it('(Codex VRM live review 28) stopped after a run whose record failure stopped the live buys: no real order promised', () => {
    const st = withSw(true, null, 'live', null);
    const b = vrmBoard(st, false, { vrm: false, vrm_refused: 'record' } as never, false, 'all');
    expect(b.sub).not.toContain('실제 계좌로 주문합니다');
    expect(b.sub).toContain('신호 / 거래 기록 실패');
    expect(b.sub).toContain('vrm_paper');                                        // (Codex VRM live review 34) both record files
    expect(b.sub).toContain('같은 날 다시 시작해도 멈춘 채');
    // (Codex VRM live review 29) a later paper run hid the record halt (vrm_refused off): still no promise, the halt is a condition
    const hidden = vrmBoard(st, false, { vrm: false, vrm_refused: 'off' } as never, false, 'all');
    expect(hidden.sub).not.toContain('실제 계좌로 주문합니다');
    expect(hidden.sub).toContain('오늘 기록 실패 중단 없음');
  });
  it('(Codex VRM live review 29) stopped, VRM live stored, the strategy mode not normal: refused, told why', () => {
    const st = withSw(true, null, 'live', null);
    for (const mode of ['edge', 'basic']) {
      const b = vrmBoard(st, false, null, false, 'all', mode);
      expect(b.run).toBe('live_refused');
      expect(b.sub).toContain(`매매 방식이 '${mode}'`);
      expect(b.sub).not.toContain('실제 계좌로 주문합니다');
    }
    expect(vrmBoard(st, false, null, false, 'all', 'edge').sub).toContain('이미 산 VWAP 실전 보유분은 VWAP 매도 설정대로');
    // (Codex VRM live review 30) stop_only refuses the new buys only: the real stop-loss sells of what it holds go on
    const so = vrmBoard(st, false, null, false, 'stop_only', 'normal');
    expect(so.sub).toContain('실전 신규 매수 안 함');
    expect(so.sub).toContain('순손실 손절만 실제 매도 주문');
    expect(vrmBoard(st, false, null, false, 'off', 'normal').sub).toContain('봇이 팔지 않음');
    // the live confirm: no real buy promised in edge / basic; normal states the start conditions
    for (const mode of ['edge', 'basic']) {
      const w = vrmLiveWarning1(false, false, 'all', mode);
      expect(w).toContain(`매매 방식이 '${mode}'`);
      expect(w).toContain('실전 신규 매수가 나가지 않습니다');
      expect(w).not.toContain('실제 계좌로 매수 주문이 나갑니다');
    }
    expect(vrmLiveWarning1(false, false, 'all', 'normal').split('\n')[0]).toContain('실전 조건(');
    expect(vrmBoard(st, false, null, false, 'all', 'normal').run).toBe('live');
    expect(vrmBoard(st, false, null, false, 'all', null).run).toBe('live');              // not read: nothing claimed
    expect(vrmBoard(withSw(true, null, 'paper', null), false, null, false, 'all', 'edge').run).toBe('paper');
  });
  it('(Codex VRM live review 31) running / last run refused with stop_only: new live buys off, the real exits not denied', () => {
    const running = vrmBoard(withSw(true, true, 'live', 'live'), true, { vrm: false, vrm_refused: 'config' } as never, false, 'stop_only');
    expect(running.run).toBe('live_refused');
    expect(running.headline).toContain('신규 매수 없음');
    expect(running.sub).toContain('실전 신규 매수를 켜지 않음');
    expect(running.sub).toContain('실제 매도 주문이 나갈 수 있음');
    expect(running.sub).not.toMatch(/실전 주문을 켜지 않음|실전 주문이 켜지지 않음/);
    const last = vrmBoard(withSw(true, null, 'live', null), false, { vrm: false, vrm_refused: 'config' } as never, false, 'stop_only');
    expect(last.sub).toContain('지난 실행에서 실전 신규 매수가 켜지지 않음');
    expect(last.sub).toContain('순손실 손절만 실제 매도 주문');
    expect(last.sub).not.toMatch(/실전 주문을 켜지 않음|실전 주문이 켜지지 않음/);
  });
  it('(Codex VRM live review 27) the board card and the detail card write one at a time', async () => {
    let release = () => {};
    const writes: string[] = [];
    const first = runVrmWrite(() => new Promise<void>((r) => { writes.push('live'); release = r; }));
    expect(vrmWriteBusy()).toBe(true);
    expect(await runVrmWrite(async () => { writes.push('off'); })).toBe(false); // the other card's OFF while live is written
    release();
    expect(await first).toBe(true);
    expect(vrmWriteBusy()).toBe(false);
    expect(await runVrmWrite(async () => { writes.push('off'); })).toBe(true);  // after it: written
    expect(writes).toEqual(['live', 'off']);
    // a failed write frees the lock
    await expect(runVrmWrite(async () => { throw new Error('x'); })).rejects.toThrow('x');
    expect(vrmWriteBusy()).toBe(false);
  });
  it('(Codex VRM live review 46) stale settings on the board: unknown, no restart claim; the running live report still wins', () => {
    for (const mode of ['live', 'paper']) {
      for (const en of [true, false]) {
        const st = { ...withSw(en, en, mode, mode), stale: true };
        const stopped = vrmBoard(st, false);
        expect(stopped.run).toBe('unknown');
        expect(stopped.sub).toContain('설정을 읽지 못함');
        expect(stopped.sub).not.toContain('실제 매수 주문 없음');
        expect(stopped.eyebrow).toContain('설정 확인 안 됨');
        const run = vrmBoard(st, true, { vrm: false, vrm_refused: 'off' });
        expect(run.run).toBe('unknown');
        expect(run.sub).not.toMatch(/재시작 후 (꺼짐|가상|실전)/);
        expect(vrmOffNote(stopped, false, true)).toBe('');
      }
    }
    const live = vrmBoard({ ...withSw(false, false, 'paper', 'paper'), stale: true }, true, { vrm: true });
    expect(live.run).toBe('live');
    expect(live.sub).toContain('실제 계좌로 주문');
    expect(live.sub).not.toContain('재시작 후 꺼짐');
    // fresh settings: as before
    expect(vrmBoard(withSw(true, null, 'paper', null), false).run).toBe('paper');
  });
  it('(Codex VRM live review 46) switch stored off while the running bot still buys: the off note says "after a restart"', () => {
    const st = withSw(false, true, 'paper', 'live');
    const b = vrmBoard(st, true, { vrm: true });
    expect([b.run, b.on]).toEqual(['live', false]);
    const note = vrmOffNote(b, true, false);
    expect(note).toContain('재시작 후 신규 매수 안 함');
    expect(note).toContain('실전 매수를 계속할 수 있음');
    expect(note.startsWith('신규 매수 안 함')).toBe(false);
    expect(vrmOffNote(vrmBoard(withSw(false, true, 'paper', 'paper'), true), true, false)).toContain('가상 매수를 계속함');
    expect(vrmOffNote(vrmBoard(withSw(false, false, 'paper', 'paper'), true), true, false)).toMatch(/^신규 매수 안 함/);
    expect(vrmOffNote(vrmBoard(st, false), false, false)).toMatch(/^신규 매수 안 함/);   // stopped: off is off
    expect(vrmOffNote(vrmBoard(withSw(true, true, 'paper', 'paper'), true), true, false)).toBe('');
  });
  it('(Codex VRM live review 47) detail card: stored off while the run buys live shows both + the restart note; unknown running = no off claim', () => {
    const st = withSw(false, true, 'paper', 'live');
    const b = vrmBoard(st, true, { vrm: true });
    expect(b.pending).toBe(true);
    expect(vrmDetailTag(st, b)).toBe('꺼짐 · 실행 중 실제 매매');
    expect(vrmPendingNote(b)).toContain('실행 중: 실제 매매');
    expect(vrmPendingNote(b)).toContain('실제 매수 주문이 나갈 수 있음');
    // stored live, running paper: the note without the off warning
    const b2 = vrmBoard(withSw(true, true, 'live', 'paper'), true);
    expect(vrmDetailTag(withSw(true, true, 'live', 'paper'), b2)).toBe('실전 · 실행 중 가상 매매');
    expect(vrmPendingNote(b2)).toBe('→ r003 재시작 후 적용 (실행 중: 가상 매매)');
    // nothing pending: the stored tag only, no note
    const same = withSw(true, true, 'paper', 'paper');
    const b3 = vrmBoard(same, true);
    expect([vrmDetailTag(same, b3), vrmPendingNote(b3)]).toEqual(['가상', '']);
    expect(vrmDetailTag(withSw(false, null, 'paper', null), vrmBoard(withSw(false, null, 'paper', null), false))).toBe('꺼짐');
    // whether a bot runs is not known: no "신규 매수 안 함"
    const off = withSw(false, null, 'paper', null);
    expect(vrmOffNote(vrmBoard(off, null), null, false)).toBe('');
    expect(vrmPendingNote(vrmBoard(off, null))).toBe('');
  });
  it('(Codex VRM live review 48) stale settings + a confirmed live run: the detail card says the real buys, no restart claim', () => {
    for (const [en, mode] of [[false, 'paper'], [true, 'paper']] as const) {
      const st = { ...withSw(en, en, mode, mode), stale: true };
      const b = vrmBoard(st, true, { vrm: true });
      expect([b.run, b.pending]).toEqual(['live', false]);
      expect(vrmDetailTag(st, b)).toBe('설정 확인 안 됨 · 실행 중 실제 매매');
      const note = vrmPendingNote(b, true);
      expect(note).toContain('실제 매수 주문이 나갈 수 있음');
      expect(note).not.toMatch(/재시작 후 (적용|꺼짐|가상|실전)/);
      // no live report: nothing said
      const u = vrmBoard(st, true, { vrm: false, vrm_refused: 'off' });
      expect([vrmDetailTag(st, u), vrmPendingNote(u, true)]).toEqual(['설정 확인 안 됨', '']);
    }
  });
  it('(Codex VRM live review 49) stale settings: no field-level restart note either', () => {
    const fresh = withSw(true, true, 'paper', 'paper');
    fresh.fields.rsiMin = { ...fresh.fields.rsiMin, effective: 50, running: 55, pending: true } as never;
    expect(vrmPendingFields(fresh)).toEqual(['rsiMin']);
    const st = { ...fresh, stale: true };
    expect(vrmPendingFields(st)).toEqual([]);
    const b = vrmBoard(st, true, { vrm: true });
    expect(b.run).toBe('live');
    expect(vrmPendingNote(b, true)).not.toMatch(/재시작 후 적용/);
  });
  it('(Codex VRM live review 50) VWAP live-on / paper-on confirms follow the stored scope, VRM mode and exit policy', () => {
    // scope all + VRM live: the direct buys are sold too, the holdings keep their exits after live off
    const t = vwapLiveOnHoldingsKo(true, true, true, false, 'all');
    expect(t).toContain('직접 매수분도 함께 매도');
    expect(t).not.toContain('직접 매수분은 팔지 않습니다');
    expect(t).toContain(VRM_VWAP_EXIT_NOTE);
    expect(t).not.toContain('직접 관리');
    // scope own + nothing keeps the exits: as before
    const own = vwapLiveOnHoldingsKo(false, false, false, false, 'all');
    expect(own).toContain('직접 매수분은 팔지 않습니다');
    expect(own).toContain('직접 관리');
    expect(vwapLiveOnHoldingsKo(null, false, false)).toContain('자동 매도 대상은 확인 안 됨');
    expect(vwapLiveOnHoldingsKo(false, null, null)).toContain('확인 안 됨');
    // paper-on: only the VWAP method's buys are paper; VRM live is told apart
    const p = vwapPaperOnKo(true, true, false, 'all');
    expect(p).toContain('VWAP 매매의 신규 매수는 실제 주문 없이');
    expect(p).toContain('VRM 매매가 실전으로 설정돼 있어');
    expect(p).toContain(VRM_VWAP_EXIT_NOTE);
    expect(p).not.toMatch(/\(실제 주문 없음,/);
    expect(vwapPaperOnKo(null, null)).toContain('실전 여부는 확인 안 됨');
    // (Codex VRM live review 51) the stored live setting vs. order eligibility: dry-run / sell off / stop_only / not normal
    for (const [dry, sell, strat, why] of [[true, 'all', 'normal', 'dry-run'], [false, 'off', 'normal', '끔(off)'],
      [false, 'stop_only', 'normal', '손절만'], [false, 'all', 'aggressive', "'aggressive'"]] as const) {
      const x = vwapPaperOnKo(true, true, dry, sell, strat);
      expect(x).toContain(why);
      expect(x).toContain('실제 매수 주문은 나가지 않습니다');
      expect(x).not.toContain('나갈 수 있습니다');
      expect(vwapPaperOnKo(null, null, dry, sell, strat)).toContain('실제 매수 주문은 나가지 않습니다');
    }
    expect(vwapPaperOnKo(true, true, false, 'all', 'normal')).toContain('나갈 수 있습니다');
    expect(vwapPaperOnKo(true, true, false, null, null)).toContain('(VWAP 매도 설정이 전체 · 매매 방식이 normal이면)');
    const plain = vwapPaperOnKo(false, false);
    expect(plain).not.toContain('VRM 매매');
    expect(plain).toContain('직접 관리');
  });
  it('(Codex VRM live review 52) one write lock for the VRM and VWAP switches: overlapping writes are refused both ways', async () => {
    const { runMethodWrite, methodWriteBusy } = await import('../../src/bot/renderer/src/components/methodWriteLock');
    let release!: () => void;
    const vrm = runVrmWrite(() => new Promise<void>((r) => { release = r; }));      // a VRM write in flight
    expect(methodWriteBusy()).toBe(true);
    const vwapRan = vi.fn(async () => {});
    expect(await runMethodWrite(vwapRan)).toBe(false);                             // the VWAP write waits
    expect(vwapRan).not.toHaveBeenCalled();
    release();
    expect(await vrm).toBe(true);
    let release2!: () => void;
    const vwap = runMethodWrite(() => new Promise<void>((r) => { release2 = r; }));  // a VWAP write in flight
    expect(vrmWriteBusy()).toBe(true);
    expect(await runVrmWrite(async () => {})).toBe(false);                        // the VRM switch waits
    release2();
    expect(await vwap).toBe(true);
    expect(vrmWriteBusy()).toBe(false);
    // the VWAP switches check the lock before their confirm and write under it
    const fs = await import('node:fs');
    const src = fs.readFileSync('src/bot/renderer/src/components/useMethodSwitch.ts', 'utf8');
    for (const fn of ['setVwapLive', 'setVwap']) {
      const end = src.indexOf('return done;', src.indexOf(`const ${fn} = async`));
      const all = src.slice(src.indexOf(`const ${fn} = async`), end);
      expect(all.indexOf('methodWriteBusy()')).toBeGreaterThan(-1);
      expect(all.indexOf('methodWriteBusy()')).toBeLessThan(all.indexOf('window.confirm'));
      expect(all).toContain('runMethodWrite(');
    }
  });
  it('(Codex VRM live review 45) stale VRM settings (the last read failed) promise no VWAP exits', () => {
    const base = { offHolds: { effective: 'true', running: 'true' }, exitWhenOff: { vwap: { effective: 'false', running: 'false' }, edge: { effective: 'false', running: 'false' } }, status: null } as never;
    for (const mode of ['live', 'paper']) {
      const st = { ...withSw(true, null, mode, null), stale: true };
      expect(vrmLiveSet(st, false)).toBeNull();
      expect(vrmLiveSet(st, true)).toBeNull();
      const c = { ...(base as object), vrm: st } as never;
      const h = offHoldings(c, 'vwap', false);
      expect(h.realExit).toBeNull();
      const text = vwapRealHoldingsKo(vrmLiveSet(st, false), h.realExit, h.dry, 'all');
      expect(text).toContain('확인 안 됨');
      expect(text).not.toContain('계속');
    }
    // the running bot's own report (live_orders.vrm true) still wins
    expect(vrmLiveSet({ ...withSw(true, null, 'paper', null), stale: true }, true, { vrm: true })).toBe(true);
    // a fresh read: as before
    expect(vrmLiveSet(withSw(true, null, 'live', null), false)).toBe(true);
    expect(vrmLiveSet(withSw(false, null, 'paper', null), false)).toBe(false);
  });
  it('(Codex live review 1) VRM set to live keeps the VWAP live book exits: the VWAP card does not say 직접 관리', () => {
    const base = { offHolds: { effective: 'true', running: 'true' }, exitWhenOff: { vwap: { effective: 'false', running: 'false' }, edge: { effective: 'false', running: 'false' } }, status: null } as never;
    expect(offHoldings(base, 'vwap', false).realExit).toBe(false);
    const live = { ...(base as object), vrm: withSw(true, null, 'live', null) } as never;
    expect(offHoldings(live, 'vwap', false).realExit).toBe(true);
    expect(offHoldings(live, 'edge', false).realExit).toBe(false);            // only the VWAP book
    expect(vrmLiveSet(withSw(true, true, 'live', 'paper'), true)).toBe(false);  // the running bot runs paper
    expect(vrmLiveSet(withSw(true, null, 'live', null), true)).toBeNull();
    expect(vrmLiveSet(undefined, false)).toBe(false);                         // a server without VRM
    expect(vrmLiveSet(withSw(true, true, 'live', null), true)).toBeNull();     // (Codex live review 2) mode not reported
    // VRM not known while the VWAP exits would be off: nothing is claimed
    const unknown = { ...(base as object), vrm: withSw(true, true, 'paper', null) } as never;
    expect(offHoldings(unknown, 'vwap', true).realExit).toBeNull();
    expect(vrmLeaveLiveNote(false, false)).toContain('직접 관리');
    // (Codex VRM live review 22) the exits that go on are told, the dry-run start sends none, unknown claims nothing
    expect(vrmLeaveLiveNote(true, false)).toContain('계속 실제 주문으로 청산');
    expect(vrmLeaveLiveNote(false, true)).toContain('VWAP_LIVE_EXIT_WHEN_OFF 켜짐');
    expect(vrmLeaveLiveNote(null, false)).toContain('확인 안 됨');
    expect(vrmLeaveLiveNote(true, true, true)).toContain('dry-run');
    expect(vrmLeaveLiveNote(true, true, true)).not.toContain('계속 실제 주문으로 청산');
    expect(vrmLiveWarning1(false, true)).toContain('직접 매수한 수량까지 함께 매도');
    expect(vrmLiveWarning1(false, null)).toContain('확인 안 됨');
    expect(vrmLiveWarning1(false, false)).not.toContain('직접 매수한 수량');
    // (Codex VRM live review 24/25) VWAP_AUTO_SELL_MODE stop_only / off: no confirm ever promises what r003 will not do
    for (const dry of [false, true]) {
      for (const scope of [true, false, null]) {
        const so = vrmLiveWarning1(dry, scope, 'stop_only');
        const of = vrmLiveWarning1(dry, scope, 'off');
        for (const w of [so, of]) {
          expect(w).not.toContain('실제 계좌로 매수 주문이 나갑니다');
          expect(w).toContain('실전 신규 매수가 나가지 않습니다');
          expect(w).not.toContain('청산 기준에 따라 매도');
        }
        expect(of).not.toContain('함께 매도');
        if (!dry) {
          expect(so).toContain('순손실 손절만');
          expect(of).toContain('봇이 팔지 않습니다');
          expect(of).not.toMatch(/매도합니다|청산합니다/);
        }
      }
    }
    expect(vrmLiveWarning1(false, false, 'all')).toContain('실제 계좌로 매수 주문이 나갑니다');
    expect(vrmLiveWarning1(false, false, null)).toContain('매도 설정이 전체이면 실제 계좌로');
    expect(vrmLeaveLiveNote(true, false, false, 'stop_only')).toContain('순손실 손절만');
    const leaveOff = vrmLeaveLiveNote(true, false, false, 'off');
    expect(leaveOff).toContain('봇이 팔지 않습니다');
    expect(leaveOff).not.toMatch(/매도합니다|청산합니다/);
    expect(vrmLeaveLiveNote(true, false, false, null)).toContain('설정 확인 안 됨');
    expect(vrmLeaveLiveNote(true, false, false, 'all')).toContain('계속 실제 주문으로');
    expect(vwapRealHoldingsKo(true, null, false, 'stop_only')).toContain('순손실 손절만');
    const realOff = vwapRealHoldingsKo(null, true, false, 'off');
    expect(realOff).toContain('봇이 팔지 않습니다');
    expect(realOff).not.toMatch(/매도합니다|청산합니다/);
    expect(vwapRealHoldingsKo(true, null, false, 'off')).not.toMatch(/매도합니다|청산합니다/);
    expect(vwapRealHoldingsKo(true, null, false, 'all')).toBe(VRM_VWAP_EXIT_NOTE);
    // (Codex VRM live review 25) off -> paper confirm: no new real buys, earlier real holdings follow the VWAP live book
    expect(VRM_ON_WARNING).not.toContain('(실제 주문 없음)');
    expect(VRM_ON_WARNING).toContain('실제 매수 주문 없음');
    expect(VRM_ON_WARNING).toContain('VWAP 실전 장부의 청산 설정대로');
    expect(vrmLiveWarning1(true, true)).toContain('dry-run 이 아닌 실행에서는 그 종목은 직접 매수한 수량까지 함께 매도');   // (Codex 23)
    expect(vrmLiveWarning1(true, true)).not.toContain('봇이 청산 기준으로 매도합니다');
    // (Codex live review 11) the running snapshot's live_orders.vrm true wins over stale running settings
    const snapLive = { ...(base as object), vrm: withSw(true, false, 'paper', 'paper'), status: { snapshot: { live_orders: { vrm: true } } } } as never;
    expect(offHoldings(snapLive, 'vwap', true).realExit).toBe(true);
    expect(vrmLiveSet(withSw(true, false, 'paper', 'paper'), true, { vrm: true })).toBe(true);
    expect(vrmLiveSet(withSw(true, false, 'paper', 'paper'), false, { vrm: true })).toBe(false);   // stopped: the stored ones
  });
  it('(Codex live review 11) the VWAP confirms say one thing about the real holdings, from both switches', () => {
    expect(vwapRealHoldingsKo(true, false)).toBe(VRM_VWAP_EXIT_NOTE);            // VRM live keeps the exits
    expect(vwapRealHoldingsKo(true, true)).toBe(VRM_VWAP_EXIT_NOTE);
    expect(vwapRealHoldingsKo(false, true)).toContain('계속 청산');              // VWAP_LIVE_EXIT_WHEN_OFF true
    expect(vwapRealHoldingsKo(false, false)).toContain('직접 관리');
    expect(vwapRealHoldingsKo(null, false)).toContain('확인 안 됨');
    expect(vwapRealHoldingsKo(false, null)).toContain('확인 안 됨');
    // (Codex VRM live review 12) a dry-run next start sends no exit order: the automatic-exit sentences never show then
    expect(vwapRealHoldingsKo(true, false, true)).toContain('dry-run');
    expect(vwapRealHoldingsKo(false, true, true)).toContain('dry-run');
    expect(vwapRealHoldingsKo(true, true, true)).not.toBe(VRM_VWAP_EXIT_NOTE);
    expect(vwapRealHoldingsKo(false, false, true)).toContain('직접 관리');
    expect(vwapPaperHoldingsKo(true)).toContain('정리');
    expect(vwapPaperHoldingsKo(false)).toContain('팔지 않습니다');
    expect(vwapPaperHoldingsKo(null)).toContain('확인 안 됨');
    for (const [a, b] of [[true, false], [false, true], [false, false]] as const) {
      const t = vwapRealHoldingsKo(a, b);
      expect(t.includes('직접 관리') && t.includes('계속')).toBe(false);          // never both
    }
  });
});

// [2026-12-21] (user: 제어 창 VRM 실전 매매인데 타임라인은 가상) the timeline badge follows the control card's state
describe('VRM timeline badge', () => {
  const st = (en: boolean, mode: string) => parseVrm({ values: { ...server.values, VRM_ENABLED: v(en, en), VRM_MODE: v(mode, mode) } })!;
  it('says 실제 when the running bot started its VRM real orders, like the card', () => {
    const b = vrmBoard(st(true, 'live'), true, { vrm: true });
    expect(b.run).toBe('live');
    expect(vrmBadge(b).slice(0, 2)).toEqual(['실제', 'live']);
  });
  it('가상 / refused / off / not known', () => {
    expect(vrmBadge(vrmBoard(st(true, 'paper'), true)).slice(0, 2)).toEqual(['가상', 'paper']);
    expect(vrmBadge(vrmBoard(st(true, 'live'), true, { vrm: false, vrm_refused: 'dry_run' })).slice(0, 2)).toEqual(['실제 · 매수 없음', 'off']);
    expect(vrmBadge(vrmBoard(st(false, 'paper'), true)).slice(0, 2)).toEqual(['꺼짐', 'off']);
    expect(vrmBadge(null)[0]).toBe('확인 안 됨');
  });
});
