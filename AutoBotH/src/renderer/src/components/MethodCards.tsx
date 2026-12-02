/*
 * Update log
 * - [2026-12-02] type=feat - (user 2026-12-02) 매매 방식 = three method cards (규칙 매매 / Edge AI 매매 / VWAP 매매), the same for all
 *   three: an ON | OFF switch; when ON the rule trade picks Normal / Extended and Edge AI / VWAP pick 가상 / 실전; Edge AI / VWAP
 *   also pick what happens to the shares they bought with real orders once real orders are off (청산 계속 / 직접 관리, server
 *   EDGE_ / VWAP_LIVE_EXIT_WHEN_OFF). Every switch is usable only while r003 is stopped (정지 first in the control tab) - the
 *   settings are read at the start. The stores go through useMethodSwitch.setUnit (the same confirmations as the six unit cards
 *   they replace) and r016.
 */
import type { ReactNode } from 'react';
import { useStore } from '../store';
import { EXIT_WHEN_OFF_KEYS, ruleVariantOf } from '../../../shared/paper';
import type { UnitInfo, UnitKey } from '../../../shared/methodUnits';
import type { TradeStrategy } from '../../../shared/strategy';

const METHOD_KO: Record<TradeStrategy, string> = { rule: '규칙 매매', edge: 'Edge AI 매매', vwap: 'VWAP 매매' };
const PAIR: Record<TradeStrategy, [UnitKey, UnitKey]> = { rule: ['rule_normal', 'rule_ext'], edge: ['edge_paper', 'edge_live'], vwap: ['vwap_paper', 'vwap_live'] };
const PAIR_KO: Record<TradeStrategy, [string, string]> = { rule: ['Normal', 'Extended'], edge: ['가상', '실전'], vwap: ['가상', '실전'] };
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

export function MethodCards({ units, botRunning, disabled, setUnit, onStored }: {
  units: UnitInfo[];
  botRunning: boolean | null;
  /** busy / not connected / another switch running */
  disabled: boolean;
  setUnit: (u: UnitInfo, on: boolean) => void;
  onStored?: () => void;
}) {
  const control = useStore((s) => s.control);
  const lock = methodLock(botRunning);
  const exitStore = async (m: 'edge' | 'vwap', keep: boolean) => {
    const text = keep
      ? `${METHOD_KO[m]} 실전을 끈 뒤에도, 실전으로 산 보유분은 ${METHOD_KO[m]} 청산 규칙(손절 / 익절 / 시간 / 15:20)으로 봇이 계속 청산합니다.`
      : `${METHOD_KO[m]} 실전을 끄면(가상으로 바꾸거나 방식을 끄면), 실전으로 산 보유분은 봇이 팔지 않습니다.\n손절도 하지 않습니다 - 직접 매도해야 합니다.`;
    if (!window.confirm(`실전 끄면 보유분: ${keep ? '청산 계속' : '직접 관리'}\n\n${text}\n\nr003 다음 시작부터 적용됩니다. 바꿀까요?`)) return;
    const key = EXIT_WHEN_OFF_KEYS[m];
    const r = await window.api.ctlSet({ [key]: keep }, { quick: true });
    const rej = r.data?.rejected?.[key];
    if (!r.ok || rej) window.alert(`설정을 바꾸지 못했습니다: ${rej || r.error || '알 수 없는 오류'}`);
    else onStored?.();
  };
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
    const ewo = m === 'rule' ? undefined : control.exitWhenOff?.[m];
    const keep = ewo ? ewo.effective !== 'false' : true;
    const state = on ? active : ua.state === 'pending' ? ua : ub.state === 'pending' ? ub : null;
    return (
      <div key={m} className={`unit-card m-${m} method-card ${on ? 'on' : ''} ${pick === 1 && m !== 'rule' ? 'live' : ''}`}>
        <div className="uc-head">
          <b>{METHOD_KO[m]}</b>
          <span className={`seg mc-sw ${off ? 'dis' : ''}`} title={lock || unitLock || '켜기 / 끄기 (r003 다음 시작부터 적용)'}>
            <button type="button" className={on ? 'on' : ''} disabled={off || !!unitLock || on === true} onClick={turnOn}>
              ON
            </button>
            <button type="button" className={on === false ? 'on off' : ''} disabled={off || on === false} onClick={turnOff}>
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
                    disabled={off || pick === i || !!u.locked}
                    title={u.locked || (i === 1 && m !== 'rule' ? '실제 계좌로 매수 주문 (확인 창 2회)' : '')}
                    onClick={() => setUnit(u, true)}
                  >
                    {PAIR_KO[m][i]}
                  </button>
                ))}
              </span>
            </div>
          )}
          {m !== 'rule' && (
            <div className="mc-row" title="실전을 끈 뒤(가상으로 바꾸거나 방식을 끔) 실전으로 산 보유분을 봇이 계속 청산할지, 직접 관리할지">
              <span className="muted">실전 끄면 보유분</span>
              <span className={`seg ${off || !ewo ? 'dis' : ''}`}>
                <button type="button" className={keep ? 'on' : ''} disabled={off || !ewo || keep} onClick={() => void exitStore(m, true)}>
                  청산 계속
                </button>
                <button type="button" className={!keep ? 'on' : ''} disabled={off || !ewo || !keep} onClick={() => void exitStore(m, false)}>
                  직접 관리
                </button>
              </span>
              {!ewo && <span className="muted small">서버 갱신 필요</span>}
              {ewo?.pending && <span className="badge-warn">재시작 후 적용</span>}
            </div>
          )}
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
      {lock && <p className="muted small mc-lock">매매 방식 설정: {lock}</p>}
    </>
  );
}
