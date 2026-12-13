/*
 * Update log
 * - [2026-12-12] type=change - (user "가상 or 실전 하나만", as the Edge AI trade) rule / VWAP 실전 = real orders only (the server's
 *   paper book buys nothing new then): '실전+가상' -> '실전', headline 실전 매매; the rule card shows 매매 above 조건값
 * - [2026-12-11] type=style - B안 카드 상단 모드 배너(실전 주황 · 가상 파랑 · 꺼짐 회색 빗금) + 자동매매 필 스위치 + 2열 라디오 선택 버튼으로 개편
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
// [2026-12-12] (user "가상 or 실전 하나만") 실전 = real orders only, the paper book buys nothing new (r029 / r033 make_runner live_on)
const PAIR_KO: Record<TradeStrategy, [string, string]> = { rule: ['Normal', 'Extended'], edge: ['가상', '실전'], vwap: ['가상', '실전'] };
const PAIR_LABEL: Record<TradeStrategy, string> = { rule: '조건값', edge: '매매', vwap: '매매' };

export type MethodBannerTone = 'live' | 'paper' | 'off';

export interface MethodCardBanner {
  tone: MethodBannerTone;
  eyebrow: string;
  headline: string;
  sub: string;
  pending: boolean;
}

/** [2026-12-11] derive the top banner copy and tone for a method card */
export function methodCardBanner(params: {
  method: TradeStrategy;
  on: boolean | null;
  isLive: boolean;
  isExt: boolean;
  rulePaperOn: boolean;
  paperLogOnly: boolean;
  state: UnitInfo | null;
  unitLock: string;
  /** [2026-12-13] the real-order switch is on but the method buys on paper (why) */
  liveBlocked?: string;
  /** [2026-12-13] the running bot trades the other mode than the stored switches: what the restart turns it to ('실전' / '가상') */
  afterRestart?: string;
}): MethodCardBanner {
  const { method, on, isLive, isExt, paperLogOnly, state, unitLock, liveBlocked, afterRestart } = params;
  const tone: MethodBannerTone = !on ? 'off' : isLive ? 'live' : 'paper';
  const pending = state?.state === 'pending';
  const statusText =
    on === null
      ? '확인 중'
      : on === false
        ? pending && state
          ? state.stateKo
          : '정지'
        : state
          ? state.stateKo
          : '실행 중';
  const eyebrow = `${METHOD_KO[method]} · ${statusText}${unitLock ? ` · ${unitLock}` : ''}`;

  if (on === null) {
    return { tone, eyebrow, headline: '확인 중', sub: '서버 상태를 불러오는 중입니다', pending };
  }
  if (on === false) {
    return { tone, eyebrow, headline: '꺼짐', sub: '신규 매수도, 보유분 매도도 하지 않음', pending };
  }

  const runningSuffix = !state || state.state === 'run' ? ' 중' : '';
  // [2026-12-12] (user) one of the two: 실전 runs no paper buys beside it (rulePaperOn kept in the params for callers)
  const headline = isLive ? `실전 매매${runningSuffix}` : `가상 매매${runningSuffix}`;

  const variantSuffix = method === 'rule' ? ` · 조건값 ${isExt ? 'Extended' : 'Normal'}` : '';
  const sub = isLive
    ? `실제 계좌로 주문합니다${variantSuffix}`
    : liveBlocked
      ? `실전 스위치 켜짐 · ${liveBlocked}`
      : method === 'edge' && paperLogOnly
      ? '신호 후보만 기록합니다'
      : `실제 주문 없이 기록만 합니다${variantSuffix}`;

  return { tone, eyebrow, headline, sub: afterRestart ? `${sub} · 재시작 후 ${afterRestart} 매매` : sub, pending };
}

/** [2026-12-13, Codex re-review] the banner's mode: what the RUNNING bot does (a unit entering new positions now), else the stored
 *  switches; afterRestart = the stored mode when it differs ('실전' / '가상'); liveBlocked = VWAP / Edge live switch on but paper */
export function methodCardMode(p: {
  method: TradeStrategy;
  on: boolean | null;
  pick: 0 | 1 | null;
  ruleMode: 'live' | 'paper' | null;
  botRunning: boolean | null;
  ua: UnitInfo;
  ub: UnitInfo;
  rpNormal?: UnitInfo;
  rpExt?: UnitInfo;
}): { isLive: boolean; afterRestart?: string; liveBlocked?: string } {
  const { method: m, on, pick, ruleMode, botRunning, ua, ub, rpNormal, rpExt } = p;
  const liveBlocked = m !== 'rule' && pick === 1 ? ub.liveBlocked : undefined;
  const runLive = (m === 'rule' ? [ua, ub] : [ub]).some((u) => u.entryRunning === true);
  const runPaper = (m === 'rule' ? [rpNormal, rpExt] : [ua]).some((u) => u?.entryRunning === true);
  const storedLive = m === 'rule' ? ruleMode === 'live' : pick === 1 && !liveBlocked;
  const runKnown = botRunning === true && (runLive || runPaper);
  const isLive = runKnown ? runLive : storedLive;
  const afterRestart = on && runKnown && isLive !== storedLive ? (storedLive ? '실전' : '가상') : undefined;
  return { isLive, ...(afterRestart ? { afterRestart } : {}), ...(liveBlocked ? { liveBlocked } : {}) };
}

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
    // [2026-12-13] VWAP real-order switch on, but the VWAP trade buys on paper (AUTO_SELL_MODE / the bot refused): the paper unit
    const { isLive: isLiveCard, afterRestart, liveBlocked } = methodCardMode({ method: m, on, pick, ruleMode, botRunning, ua, ub, rpNormal, rpExt });
    const active = m === 'rule' ? (ruleMode === 'paper' && rpCur ? rpCur : rlCur) : isExt && !liveBlocked ? ub : ua;
    // ON from OFF: rule starts safely in paper when supported (else live fallback); Edge AI / VWAP in paper first
    const turnOn = () => {
      if (m === 'rule') {
        const ext = ruleVariantOf(control.ruleVariant?.effective) === 'extended';
        const target = hasRulePaper ? (ext ? rpExt! : rpNormal!) : ext ? ub : ua;
        setUnit(target, true);
      } else setUnit(ua, true);
    };
    const turnOff = () => setUnit(m === 'rule' ? active : ua, false);
    // When 실전 turns back to 가상, show pending state of the live unit if it is still shutting down until restart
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
    // [2026-12-13, Codex re-review] the banner (live / paper, "실제 계좌로 주문합니다") says what the RUNNING bot does (isLiveCard
    // above); the switches and the restart note what is stored - real orders going out never look like paper (or the other way)
    const banner = methodCardBanner({
      method: m,
      on,
      isLive: isLiveCard,
      isExt,
      rulePaperOn: m === 'rule' && control.rulePaperMode?.effective === 'paper',
      paperLogOnly: control.paperLogOnly?.effective === 'true',
      state,
      unitLock,
      liveBlocked,
      afterRestart,
    });
    const variantTargets = m === 'rule' ? [ruleMode === 'paper' && rpNormal ? rpNormal : ua, ruleMode === 'paper' && rpExt ? rpExt : ub] : [ua, ub];
    return (
      <div key={m} className={`unit-card m-${m} method-card mc-tone-${banner.tone}${on ? ' on' : ''}${isLiveCard ? ' live' : ''}${banner.pending ? ' pending' : ''}`}>
        <div className="mc-banner" title="실행 중인 봇이 알려 준 값 기준 (스위치는 저장된 설정)">
          <div className="mc-eyebrow">{banner.eyebrow}</div>
          <div className="mc-headline">{banner.headline}</div>
          <div className="mc-sub">{banner.sub}</div>
        </div>
        <div className="mc-body">
          <div className="mc-row mc-toggle-row">
            <span className="mc-lbl">자동매매</span>
            <button
              type="button"
              role="switch"
              aria-checked={on === true}
              aria-label={`${METHOD_KO[m]} 자동매매`}
              className={`mc-pill-sw${on ? ' on' : ''}${off ? ' dis' : ''}`}
              disabled={off || (!on && !!unitLock)}
              title={lock || unitLock || '켜기 / 끄기 (r003 다음 시작부터 적용)'}
              onClick={() => (on ? turnOff() : turnOn())}
            >
              <span className="mc-pill-txt">{on ? '켜짐' : '꺼짐'}</span>
              <span className="mc-pill-knob" aria-hidden="true" />
            </button>
          </div>
          {/* [2026-12-12] (user) rule card order: 매매 (가상 / 실전) first, then 조건값 (Normal / Extended) */}
          {on && m === 'rule' && rpCur && (
            <div className="mc-row mc-opt-row">
              <span className="mc-lbl">매매</span>
              <div className={`mc-opt-grid${off ? ' dis' : ''}`} role="radiogroup" aria-label="규칙 매매 실행 모드">
                <button
                  type="button"
                  role="radio"
                  aria-checked={ruleMode === 'paper'}
                  className={`mc-opt paper${ruleMode === 'paper' ? ' on' : ''}`}
                  disabled={off || ruleMode === 'paper' || !!modeLock(rpCur)}
                  title={lock || modeLock(rpCur) || '실제 주문 없이 실시간 가상 매수 / 매도'}
                  onClick={() => setUnit(rpCur, true)}
                >
                  <span className="mc-dot" aria-hidden="true" />
                  <span>가상</span>
                </button>
                <button
                  type="button"
                  role="radio"
                  aria-checked={ruleMode === 'live'}
                  className={`mc-opt live${ruleMode === 'live' ? ' on' : ''}`}
                  disabled={off || ruleMode === 'live' || !!modeLock(rlCur)}
                  title={lock || modeLock(rlCur) || '실제 계좌로 매수 주문 · 실전 중에는 가상 신규 매수 없음 (확인 창 2회)'}
                  onClick={() => setUnit(rlCur, true)}
                >
                  <span className="mc-dot" aria-hidden="true" />
                  <span>실전</span>
                </button>
              </div>
            </div>
          )}
          {on && (
            <div className="mc-row mc-opt-row">
              <span className="mc-lbl">{PAIR_LABEL[m]}</span>
              <div className={`mc-opt-grid${off ? ' dis' : ''}`} role="radiogroup" aria-label={`${METHOD_KO[m]} ${PAIR_LABEL[m]}`}>
                {variantTargets.map((u, i) => {
                  const selected = pick === i;
                  const toneCls = m === 'rule' ? 'variant' : i === 1 ? 'live' : 'paper';
                  return (
                    <button
                      key={u.key}
                      type="button"
                      role="radio"
                      aria-checked={selected}
                      className={`mc-opt ${toneCls}${selected ? ' on' : ''}`}
                      disabled={off || selected || !!modeLock(u)}
                      title={lock || modeLock(u) || (i === 1 && m !== 'rule' ? '실제 계좌로 매수 주문 (확인 창 2회)' : '')}
                      onClick={() => setUnit(u, true)}
                    >
                      <span className="mc-dot" aria-hidden="true" />
                      <span>{PAIR_KO[m][i]}</span>
                    </button>
                  );
                })}
              </div>
            </div>
          )}
          {on === false && (
            <p className="mc-off-note">
              보유분은 직접 관리하세요. 켜면 {m === 'rule' && !hasRulePaper ? '실전' : '가상'} 모드로 다시 시작합니다.
            </p>
          )}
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
