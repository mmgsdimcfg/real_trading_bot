/*
 * Update log
 * - [2026-12-02] type=feat - (user 2026-12-02) 매매 방식 = three method cards (규칙 매매 / Edge AI 매매 / VWAP 매매), the same for all
 *   three: an ON | OFF switch; when ON the rule trade picks Normal / Extended and Edge AI / VWAP pick 가상 / 실전. OFF = no buy and no
 *   sell of the method's holdings, 가상 = paper only (the shares bought with real orders are the user's) - a line under the switch says
 *   so (user 2026-12-02; server METHOD_OFF_HOLDS / *_LIVE_EXIT_WHEN_OFF False). Every switch is usable only while r003 is stopped (정지 first in the control tab) - the
 *   settings are read at the start. The stores go through useMethodSwitch.setUnit (the same confirmations as the six unit cards
 *   they replace) and r016.
 */
import type { ReactNode } from 'react';
import { useStore } from '../store';
import { ruleVariantOf } from '../../../shared/paper';
import type { UnitInfo, UnitKey } from '../../../shared/methodUnits';
import type { TradeStrategy } from '../../../shared/strategy';

const METHOD_KO: Record<TradeStrategy, string> = { rule: '규칙 매매', edge: 'Edge AI 매매', vwap: 'VWAP 매매' };
const PAIR: Record<TradeStrategy, [UnitKey, UnitKey]> = { rule: ['rule_normal', 'rule_ext'], edge: ['edge_paper', 'edge_live'], vwap: ['vwap_paper', 'vwap_live'] };
// [2026-12-07] VWAP 실전 = real orders + the paper book on the same signals (r029 make_runner)
const PAIR_KO: Record<TradeStrategy, [string, string]> = { rule: ['Normal', 'Extended'], edge: ['가상', '실전'], vwap: ['가상', '실전+가상'] };
const PAIR_LABEL: Record<TradeStrategy, string> = { rule: '조건값', edge: '매매', vwap: '매매' };

/** the method's on state and which of its two units is on (null = not known) */
export function methodState(units: UnitInfo[], m: TradeStrategy): { on: boolean | null; pick: 0 | 1 | null } {
  if (m === 'rule') {
    const rl = [units.find((u) => u.key === 'rule_normal'), units.find((u) => u.key === 'rule_ext')];
    const rp = [units.find((u) => u.key === 'rule_normal_paper'), units.find((u) => u.key === 'rule_ext_paper')];
    if (rl[0]?.switchOn || rp[0]?.switchOn) return { on: true, pick: 0 };
    if (rl[1]?.switchOn || rp[1]?.switchOn) return { on: true, pick: 1 };
    if ((!rl[0] || rl[0].switchOn === null) && (!rp[0] || rp[0].switchOn === null)) return { on: null, pick: null };
    return { on: false, pick: null };
  }
  const [a, b] = PAIR[m].map((k) => units.find((u) => u.key === k));
  if (!a || !b || a.switchOn === null || b.switchOn === null) return { on: null, pick: null };
  if (a.switchOn) return { on: true, pick: 0 };
  if (b.switchOn) return { on: true, pick: 1 };
  return { on: false, pick: null };
}

/** [2026-12-11] whether the rule method is currently set to paper-only or live(+paper) */
export function ruleModeOf(units: UnitInfo[]): 'paper' | 'live' | null {
  if (units.some((u) => (u.key === 'rule_normal' || u.key === 'rule_ext') && u.switchOn === true)) return 'live';
  if (units.some((u) => (u.key === 'rule_normal_paper' || u.key === 'rule_ext_paper') && u.switchOn === true)) return 'paper';
  return null;
}

/** why the switches are locked ('' = usable): only while r003 is stopped */
export function methodLock(botRunning: boolean | null): string {
  if (botRunning === null) return '봇 상태 확인 중';
  if (botRunning) return '실행 중 - 위 "정지" 후 바꿀 수 있습니다';
  return '';
}

export function MethodOption({ name, checked, disabled, title, onSelect, children }: {
  name: string;
  checked: boolean;
  disabled: boolean;
  title?: string;
  onSelect: () => void;
  children: ReactNode;
}) {
  return (
    <label className={`opt-card${checked ? ' on' : ''}${checked || disabled ? ' dis' : ''}`} title={title}>
      <input type="radio" name={name} checked={checked} disabled={disabled} onChange={(e) => {
        if (e.currentTarget.checked && !checked) onSelect();
      }} />
      <span className="opt-txt">{children}</span>
    </label>
  );
}

export function MethodCards({ units, botRunning, disabled, modeLock, setUnit }: {
  units: UnitInfo[];
  botRunning: boolean | null;
  /** busy / not connected / another switch running */
  disabled: boolean;
  modeLock: (u: UnitInfo) => string;
  setUnit: (u: UnitInfo, on: boolean) => void;
}) {
  const control = useStore((s) => s.control);
  const lock = methodLock(botRunning);
  const card = (m: TradeStrategy): ReactNode => {
    const [ka, kb] = PAIR[m];
    const ua = units.find((u) => u.key === ka);
    const ub = units.find((u) => u.key === kb);
    if (!ua || !ub) return null;
    const rpNormal = m === 'rule' ? units.find((u) => u.key === 'rule_normal_paper') : undefined;
    const rpExt = m === 'rule' ? units.find((u) => u.key === 'rule_ext_paper') : undefined;
    const { on, pick } = methodState(units, m);
    const ruleMode = m === 'rule' ? ruleModeOf(units) : null;
    const hasRulePaper = m === 'rule' && !!rpNormal && !!rpExt && rpNormal.switchOn !== null;
    const isExt = pick === 1;
    const rlCur = isExt ? ub : ua;
    const rpCur = m === 'rule' ? (isExt ? rpExt : rpNormal) : undefined;
    const unitLock = ua.locked || ub.locked;
    const off = disabled || !!lock || on === null;
    const active = m === 'rule' ? (ruleMode === 'paper' && rpCur ? rpCur : rlCur) : isExt ? ub : ua;
    // ON from OFF: rule starts safely in paper when supported (else live fallback); Edge AI / VWAP in paper first
    const turnOn = () => {
      if (m === 'rule') {
        const ext = ruleVariantOf(control.ruleVariant?.effective) === 'extended';
        const target = hasRulePaper ? (ext ? rpExt! : rpNormal!) : ext ? ub : ua;
        setUnit(target, true);
      } else setUnit(ua, true);
    };
    const turnOff = () => setUnit(m === 'rule' ? active : ua, false);
    // When 실전+가상 turns back to 가상, show pending state of the live unit if it is still shutting down until restart
    const state = on
      ? m === 'rule'
        ? ruleMode === 'paper' && rlCur.state === 'pending'
          ? rlCur
          : active
        : pick === 0 && ub.state === 'pending'
          ? ub
          : active
      : ua.state === 'pending'
        ? ua
        : ub.state === 'pending'
          ? ub
          : rpNormal?.state === 'pending'
            ? rpNormal
            : rpExt?.state === 'pending'
              ? rpExt
              : null;
    const isLiveCard = m === 'rule' ? ruleMode === 'live' : pick === 1;
    const variantTargets = m === 'rule' ? [ruleMode === 'paper' && rpNormal ? rpNormal : ua, ruleMode === 'paper' && rpExt ? rpExt : ub] : [ua, ub];
    return (
      <div key={m} className={`unit-card m-${m} method-card ${on ? 'on' : ''} ${isLiveCard ? 'live' : ''}`}>
        <div className="uc-head">
          <b>{METHOD_KO[m]}</b>
          <span className={`seg mc-sw ${off ? 'dis' : ''}`} role="group" aria-label={METHOD_KO[m]} title={lock || unitLock || '켜기 / 끄기 (r003 다음 시작부터 적용)'}>
            <button type="button" className={on ? 'on' : ''} aria-pressed={on === true} disabled={off || !!unitLock || on === true} onClick={turnOn}>
              ON
            </button>
            <button type="button" className={on === false ? 'on off' : ''} aria-pressed={on === false} disabled={off || on === false} onClick={turnOff}>
              OFF
            </button>
          </span>
        </div>
        <div className="mc-body">
          {on && (
            <div className="mc-row">
              <span className="muted">{PAIR_LABEL[m]}</span>
              <span className={`seg ${off ? 'dis' : ''}`}>
                {variantTargets.map((u, i) => (
                  <button
                    key={u.key}
                    type="button"
                    className={`${pick === i ? 'on' : ''} ${i === 1 && m !== 'rule' ? 'live' : ''}`}
                    aria-pressed={pick === i}
                    disabled={off || pick === i || !!modeLock(u)}
                    title={lock || modeLock(u) || (i === 1 && m !== 'rule' ? '실제 계좌로 매수 주문 (확인 창 2회)' : '')}
                    onClick={() => setUnit(u, true)}
                  >
                    {PAIR_KO[m][i]}
                  </button>
                ))}
              </span>
            </div>
          )}
          {on && m === 'rule' && rpCur && (
            <div className="mc-row">
              <span className="muted">매매</span>
              <span className={`seg ${off ? 'dis' : ''}`}>
                <button
                  type="button"
                  className={ruleMode === 'paper' ? 'on' : ''}
                  aria-pressed={ruleMode === 'paper'}
                  disabled={off || ruleMode === 'paper' || !!modeLock(rpCur)}
                  title={lock || modeLock(rpCur) || '실제 주문 없이 실시간 가상 매수 / 매도'}
                  onClick={() => setUnit(rpCur, true)}
                >
                  가상
                </button>
                <button
                  type="button"
                  className={`${ruleMode === 'live' ? 'on live' : 'live'}`}
                  aria-pressed={ruleMode === 'live'}
                  disabled={off || ruleMode === 'live' || !!modeLock(rlCur)}
                  title={lock || modeLock(rlCur) || '실제 계좌로 매수 주문 · 같은 조건 가상 장부 병행 기록 (확인 창 2회)'}
                  onClick={() => setUnit(rlCur, true)}
                >
                  {hasRulePaper ? '실전+가상' : '실전'}
                </button>
              </span>
            </div>
          )}
          <p className="muted small mc-note">
            {on === false
              ? '꺼짐: 신규 매수도, 보유분 매도도 하지 않음 (직접 관리)'
              : m === 'rule'
                ? ruleMode === 'paper'
                  ? '가상: 실제 주문 없이 선택한 조건값으로 가상 매수 / 매도와 기록만 · 실전 보유분은 직접 관리'
                  : hasRulePaper
                    ? '실전: 규칙대로 실제 계좌 매수 / 매도 · 같은 조건을 가상 장부에도 기록'
                    : '켜짐: 규칙대로 실제 매수 / 매도'
                : pick === 1
                  ? m === 'vwap'
                    ? '실전: 실제 계좌로 매수 / 매도 · 같은 신호를 가상 장부에도 기록'
                    : '실전: 실제 계좌로 매수 / 매도'
                  : m === 'edge' && control.paperLogOnly?.effective === 'true'
                    ? '가상: 신호 후보만 기록 · 실전으로 산 보유분은 직접 관리'
                    : '가상: 실제 주문 없이 가상 매수 / 매도와 기록만 · 실전으로 산 보유분은 직접 관리'}
          </p>
          <p className={`uc-state ust-${state ? state.state : on ? active.state : 'stop'}`} title="실행 중인 봇이 알려 준 값 기준 (스위치는 저장된 설정)">
            {state ? state.stateKo : '꺼짐'}
            {unitLock ? <span className="muted"> · {unitLock}</span> : null}
          </p>
        </div>
      </div>
    );
  };
  return (
    <>
      <div className="unit-cards tiles ctl method-cards">{(['rule', 'edge', 'vwap'] as TradeStrategy[]).map(card)}</div>
    </>
  );
}
