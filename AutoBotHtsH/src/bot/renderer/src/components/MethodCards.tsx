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
  const [a, b] = PAIR[m].map((k) => units.find((u) => u.key === k));
  if (!a || !b || a.switchOn === null || b.switchOn === null) return { on: null, pick: null };
  if (a.switchOn) return { on: true, pick: 0 };
  if (b.switchOn) return { on: true, pick: 1 };
  return { on: false, pick: null };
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
    const { on, pick } = methodState(units, m);
    const unitLock = ua.locked || ub.locked;
    const off = disabled || !!lock || on === null;
    const active = pick === 1 ? ub : ua;
    // ON from OFF: the rule trade with its stored variant, Edge AI / VWAP in paper first (real orders by their own pick)
    const turnOn = () => setUnit(m === 'rule' ? (ruleVariantOf(control.ruleVariant?.effective) === 'extended' ? ub : ua) : ua, true);
    const turnOff = () => setUnit(m === 'rule' ? active : ua, false);
    // [2026-12-07 Gemini round 2] VWAP 실전+가상 running, the stored pick now 가상: the paper unit still runs, the real one ends at
    // the restart - its "실행 중 · 재시작 후 꺼짐" is the state to show (was hidden behind the paper unit's "실행 중")
    const state = on
      ? m !== 'rule' && pick === 0 && ub.state === 'pending'
        ? ub
        : active
      : ua.state === 'pending' ? ua : ub.state === 'pending' ? ub : null;
    return (
      <div key={m} className={`unit-card m-${m} method-card ${on ? 'on' : ''} ${pick === 1 && m !== 'rule' ? 'live' : ''}`}>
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
                {[ua, ub].map((u, i) => (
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
          <p className="muted small mc-note">
            {on === false
              ? '꺼짐: 신규 매수도, 보유분 매도도 하지 않음 (직접 관리)'
              : m === 'rule'
                ? '켜짐: 규칙대로 실제 매수 / 매도'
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
