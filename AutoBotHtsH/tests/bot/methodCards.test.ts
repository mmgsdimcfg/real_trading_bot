/*
 * Update log
 * - [2026-12-02] type=test - (user 2026-12-02) the three method cards: a method's on state / which of its pair is on, and the lock
 *   (method switches only while r003 is stopped)
 */
import { describe, expect, it } from 'vitest';
import { methodCardBanner, methodCardMode, methodLock, methodState, ruleModeOf } from '../../src/bot/renderer/src/components/MethodCards';
import type { UnitInfo, UnitKey } from '../../src/bot/shared/methodUnits';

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
  it('formats method card banners for live+paper, paper, off, bot stopped, and pending off states', () => {
    const runState = { ...u('rule_ext', true), state: 'run', stateKo: '실행 중' } as UnitInfo;
    expect(methodCardBanner({
      method: 'rule',
      on: true,
      isLive: true,
      isExt: true,
      rulePaperOn: true,
      paperLogOnly: false,
      state: runState,
      unitLock: '',
    })).toEqual({
      tone: 'live',
      eyebrow: '규칙 매매 · 실행 중',
      headline: '실전 매매 중',   // [2026-12-12] (user) 가상 or 실전 one of the two
      sub: '실제 계좌로 주문합니다 · 조건값 Extended',
      pending: false,
    });

    expect(methodCardBanner({
      method: 'rule',
      on: true,
      isLive: true,
      isExt: false,
      rulePaperOn: false,
      paperLogOnly: false,
      state: runState,
      unitLock: '',
    })).toEqual({
      tone: 'live',
      eyebrow: '규칙 매매 · 실행 중',
      headline: '실전 매매 중',
      sub: '실제 계좌로 주문합니다 · 조건값 Normal',
      pending: false,
    });

    expect(methodCardBanner({
      method: 'edge',
      on: false,
      isLive: false,
      isExt: false,
      rulePaperOn: false,
      paperLogOnly: false,
      state: null,
      unitLock: '',
    })).toEqual({
      tone: 'off',
      eyebrow: 'Edge AI 매매 · 정지',
      headline: '꺼짐',
      sub: '신규 매수도, 보유분 매도도 하지 않음',
      pending: false,
    });

    const vwapRun = { ...u('vwap_paper', true), state: 'run', stateKo: '실행 중' } as UnitInfo;
    expect(methodCardBanner({
      method: 'vwap',
      on: true,
      isLive: false,
      isExt: false,
      rulePaperOn: false,
      paperLogOnly: false,
      state: vwapRun,
      unitLock: '',
    })).toEqual({
      tone: 'paper',
      eyebrow: 'VWAP 매매 · 실행 중',
      headline: '가상 매매 중',
      sub: '실제 주문 없이 기록만 합니다',
      pending: false,
    });

    const botOff = { ...u('rule_ext', true), state: 'botoff', stateKo: '봇 꺼짐' } as UnitInfo;
    expect(methodCardBanner({
      method: 'rule',
      on: true,
      isLive: true,
      isExt: false,
      rulePaperOn: true,
      paperLogOnly: false,
      state: botOff,
      unitLock: '',
    })).toMatchObject({
      tone: 'live',
      eyebrow: '규칙 매매 · 봇 꺼짐',
      headline: '실전 매매',
    });

    const vwapBotOff = { ...u('vwap_paper', true), state: 'botoff', stateKo: '봇 꺼짐' } as UnitInfo;
    expect(methodCardBanner({
      method: 'vwap',
      on: true,
      isLive: false,
      isExt: false,
      rulePaperOn: false,
      paperLogOnly: false,
      state: vwapBotOff,
      unitLock: '',
    })).toMatchObject({
      tone: 'paper',
      eyebrow: 'VWAP 매매 · 봇 꺼짐',
      headline: '가상 매매',
    });

    const pendingOff = { ...u('edge_live', false), state: 'pending', stateKo: '재시작 후 꺼짐' } as UnitInfo;
    expect(methodCardBanner({
      method: 'edge',
      on: false,
      isLive: false,
      isExt: false,
      rulePaperOn: false,
      paperLogOnly: false,
      state: pendingOff,
      unitLock: '',
    })).toMatchObject({
      tone: 'off',
      eyebrow: 'Edge AI 매매 · 재시작 후 꺼짐',
      headline: '꺼짐',
      pending: true,
    });

    // [2026-12-13, Codex re-review] VWAP real-order switch on, but the VWAP trade buys on paper: a paper banner with the reason
    expect(methodCardBanner({
      method: 'vwap',
      on: true,
      isLive: false,
      isExt: true,
      rulePaperOn: false,
      paperLogOnly: false,
      state: vwapRun,
      unitLock: '',
      liveBlocked: '자동 매도 방식이 all 이 아님 · 가상 매매로 동작',
    })).toEqual({
      tone: 'paper',
      eyebrow: 'VWAP 매매 · 실행 중',
      headline: '가상 매매 중',
      sub: '실전 스위치 켜짐 · 자동 매도 방식이 all 이 아님 · 가상 매매로 동작',
      pending: false,
    });
  });

  it('[2026-12-13, Codex re-review] the banner mode follows the running bot, the stored switch only adds the restart note', () => {
    const unit = (key: UnitKey, switchOn: boolean, entryRunning: boolean | null, extra: Partial<UnitInfo> = {}): UnitInfo =>
      ({ ...u(key, switchOn), entryRunning, ...extra }) as UnitInfo;
    // real VWAP orders going out, the live switch stored off: live until the restart, then paper
    expect(methodCardMode({ method: 'vwap', on: true, pick: 0, ruleMode: null, botRunning: true,
      ua: unit('vwap_paper', true, false), ub: unit('vwap_live', false, true) })).toEqual({ isLive: true, afterRestart: '가상' });
    // paper running, the live switch stored on: paper until the restart, then live
    expect(methodCardMode({ method: 'vwap', on: true, pick: 1, ruleMode: null, botRunning: true,
      ua: unit('vwap_paper', false, true), ub: unit('vwap_live', true, false) })).toEqual({ isLive: false, afterRestart: '실전' });
    // live switch on, but the bot buys on paper (AUTO_SELL_MODE / refused): paper, no restart note
    expect(methodCardMode({ method: 'vwap', on: true, pick: 1, ruleMode: null, botRunning: true,
      ua: unit('vwap_paper', false, true), ub: unit('vwap_live', true, false, { liveBlocked: 'x' }) })).toEqual({ isLive: false, liveBlocked: 'x' });
    // the bot is stopped: the stored switch
    expect(methodCardMode({ method: 'vwap', on: true, pick: 1, ruleMode: null, botRunning: false,
      ua: unit('vwap_paper', false, null), ub: unit('vwap_live', true, null) })).toEqual({ isLive: true });
    // rule: live rule buys running, the paper mode stored
    expect(methodCardMode({ method: 'rule', on: true, pick: 0, ruleMode: 'paper', botRunning: true,
      ua: unit('rule_normal', false, true), ub: unit('rule_ext', false, false),
      rpNormal: unit('rule_normal_paper', true, false), rpExt: unit('rule_ext_paper', false, false) })).toEqual({ isLive: true, afterRestart: '가상' });
    expect(methodCardBanner({ method: 'vwap', on: true, isLive: true, isExt: false, rulePaperOn: false, paperLogOnly: false,
      state: { ...u('vwap_live', false), state: 'pending', stateKo: '실행 중 · 재시작 후 꺼짐' } as UnitInfo, unitLock: '', afterRestart: '가상' }))
      .toMatchObject({ tone: 'live', headline: '실전 매매', sub: '실제 계좌로 주문합니다 · 재시작 후 가상 매매' });
  });
});
