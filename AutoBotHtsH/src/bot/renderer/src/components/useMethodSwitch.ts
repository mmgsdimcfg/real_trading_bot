/*
 * Update log
 * - [2026-11-27] type=refactor - The trading-method on / off handlers of the control tab (규칙 매매, Edge AI 매매 + its real orders,
 *   VWAP 매매 + its real orders), moved here unchanged so the method board (MethodView, user 2026-11-27: switch a method on / off
 *   on that page) uses the very same checks, warnings and confirmations. Every change goes through r016 (window.api.ctlSet) and
 *   is applied by an r003 restart - nothing is ordered or judged here.
 * - [2026-11-28] type=feat - every handler resolves true when the change was stored (the method board chains "method on" and
 *   "real orders on" for its paper / real cards and must stop when the first step was cancelled)
 * - [2026-11-29] type=feat - setUnit: the switch of one of the six units (user 2026-11-28: the on / off of the method board moves to
 *   the control tab as it is). Moved here from MethodView unchanged for Edge AI / VWAP (paper and real: one of the two), plus the
 *   rule pair 규칙 Normal / Extended (RULE_BUY_ENABLED + RULE_TRADE_VARIANT stored in one step, one of the two on)
 * - [2026-12-02] type=fix - (user 2026-12-02: OFF = no buy and no sell, 가상 = no real trading) the confirmations say so: OFF stops
 *   new buys AND the sells of the method's holdings (rule: no sell conditions / closes; Edge AI / VWAP: paper and real), real off =
 *   paper only, the shares bought with real orders are the user's (server METHOD_OFF_HOLDS / *_LIVE_EXIT_WHEN_OFF False)
 * - [2026-12-25] type=change - (user dual-basis-swing-20261225 step 1, one fixed mode per method) VWAP real on from off stores
 *   VWAP_TRADE_MODE paper + VWAP_TRADE_LIVE_ORDERS true together and VWAP real off turns VWAP off (VWAP paper alone is refused by
 *   r016); real rules no longer keep RULE_PAPER_MODE paper beside them
 * - [2026-12-01] type=perf - every store is ctlSet(..., { quick: true }) (user 2026-12-01): the switch is free again once the mode
 *   states are read back (~0.4 s); the condition JSON / status / NXT are re-read in the background
 */

import { EDGE_BOTH_KO, EDGE_BOTH_SET } from '../../../shared/barBasis';
import { useStore } from '../store';
import {
  AUTO_SELL_KO,
  autoSellOf,
  comboChanges,
  EDGE_LIVE_KEY,
  EDGE_LIVE_ON_WARNING,
  RULE_BUY_KEY,
  RULE_PAPER_MODE_KEY,
  RULE_VARIANT_KEY,
  RULE_VARIANT_KO,
  RULE_VARIANT_NOTE,
  ruleVariantOf,
  type RuleVariant,
  TRADE_KIND_KO,
  tradeModeOf,
  VWAP_LIVE_KEY,
  VWAP_LIVE_ON_WARNING,
  VWAP_MODE_KEY,
  VWAP_STEPS,
  type EdgeModelInfo,
} from '../../../shared/paper';

import { TRADE_STRATEGY_KO } from '../../../shared/strategy';
import { vrmLiveSet, vwapLiveOnHoldingsKo, vwapPaperHoldingsKo, vwapPaperOnKo, vwapRealHoldingsKo } from '../../../shared/vrm';
import { offHoldings } from './MethodCards';
import { methodWriteBusy, runMethodWrite } from './methodWriteLock';
import { UNIT_VARIANT, type UnitInfo } from '../../../shared/methodUnits';

export type ServerKind = 'rules' | 'paper';

export interface MethodSwitch {
  /** stored settings (what the switches show; the running bot may differ until its restart) */
  rulesOn: boolean;
  rulePaperOn: boolean;
  edgeOn: boolean;
  edgeLiveOn: boolean;
  vwapOn: boolean;
  vwapLiveOn: boolean;
  /** the server knows the switch (false: older server / state not read yet - the control is locked) */
  has: { rules: boolean; rulePaper: boolean; edge: boolean; edgeLive: boolean; vwap: boolean; vwapLive: boolean };
  /** TRADING_STRATEGY_MODE is the rule-based one (normal): the rule / Edge AI switches apply */
  normalMode: boolean;
  /** each resolves true when the change was stored (false: cancelled, refused or not needed) */
  setServerKind: (kind: ServerKind, on: boolean) => Promise<boolean>;
  setRuleMode: (variant: RuleVariant, mode: 'off' | 'paper' | 'live') => Promise<boolean>;
  setEdgeLive: (on: boolean) => Promise<boolean>;
  setVwap: (on: boolean) => Promise<boolean>;
  setVwapLive: (on: boolean) => Promise<boolean>;
  /** [2026-11-29] the switch of one unit card (rule Normal / Extended, a method's paper / real): one of a pair is on */
  setUnit: (u: UnitInfo, on: boolean) => void;
}

/** `edgeModel`: undefined = not loaded (the server decides whether real Edge AI orders may be switched on) */
export function useMethodSwitch(opts: { setBusy: (b: boolean) => void; edgeModel: EdgeModelInfo | null | undefined }): MethodSwitch {
  const control = useStore((s) => s.control);
  const bumpHistory = useStore((s) => s.bumpHistory);
  const setModeBusy = opts.setBusy;
  const edgeModel = opts.edgeModel;
  const paper = control.paper;
  const strategy = control.strategy;
  const tradeMode = tradeModeOf(strategy?.effective, paper?.effective);
  const ruleBuy = control.ruleBuy;
  const rulePaperMode = control.rulePaperMode;
  const normalMode = !strategy || tradeMode === 'rules' || tradeMode === 'rules+paper';
  const rulesOn = ruleBuy ? ruleBuy.effective === 'true' : true;
  const rulePaperOn = rulePaperMode?.effective === 'paper';
  const paperOn = tradeMode === 'rules+paper';
  const vwapMode = control.vwapMode;
  const vwapOn = vwapMode?.effective === 'paper';
  const vwapLive = control.vwapLive;
  const vwapLiveOn = vwapOn && vwapLive?.effective === 'true';
  const vwapLimits = control.vwapLiveLimits;
  const edgeAutoSellMode = autoSellOf((control.strategySell?.edge?.mode ?? control.autoSell)?.effective);
  const vwapAutoSellMode = autoSellOf((control.strategySell?.vwap?.mode ?? control.autoSell)?.effective);
  const edgeLive = control.edgeLive;
  const liveOn = edgeLive ? edgeLive.effective === 'true' : false;
  const liveLimits = control.edgeLiveLimits;
  const modelNotPromoted = edgeModel !== undefined && !edgeModel?.promoted;

  const setVwapLive = async (on: boolean): Promise<boolean> => {
    if (!vwapLive) return false;
    if (methodWriteBusy()) return false;        // (Codex VRM live review 52) a VRM / VWAP write is running: its confirm would be stale
    if (on && vwapAutoSellMode !== 'all') {
      window.alert('VWAP 매매 실제 매매는 VWAP 자동 매도가 "전체 자동"일 때만 켤 수 있습니다 (신규 VWAP 매수의 조건).');
      return false;
    }
    const lim = vwapLimits;
    const limText = lim
      ? `1회 ${lim.order.effective.toLocaleString('ko-KR')}원 · 동시 ${lim.positions.effective}종목 · 하루 ${lim.entries.effective}회 · 하루 손실 ${lim.loss.effective.toLocaleString('ko-KR')}원`
      : '서버 기본 한도';
    const text = on
      ? `${VWAP_LIVE_ON_WARNING}\n\n한도: ${limText}\n` +
        '주문: 정규장 14:30 까지, 매도1호가 지정가 1회 (재주문 없음). 청산: 위 청산 기준 / 15:20.\n' +
        '제어 매매 시간의 NXT 매매(ENABLE_NXT_TRADING)가 켜져 있고 VWAP 매매 시간이 프리 / 애프터이면 NXT 종목은 장후 15:35~19:30 에도 매수하고, 당일 청산 켜짐이면 19:59:50 에 청산합니다.\n' +
        // (Codex VRM live review 50) the sell scope and the exits after live off from the stored settings
        vwapLiveOnHoldingsKo(control.strategySell?.vwap?.scope ? control.strategySell.vwap.scope.effective === 'all' : null,
          vrmLiveSet(control.vrm, false), offHoldings(control, 'vwap', false).realExit, offHoldings(control, 'vwap', false).dry,
          control.strategySell?.vwap?.mode?.effective ?? null) + '\n' +
        '켜져 있는 동안 VWAP 가상 매매는 새로 사지 않습니다 (가상 or 실전 하나만 · 이미 열린 가상 보유만 청산).'
      // (Codex VRM live review 23) only the new VWAP live buys stop; the next sentence says what happens to the real holdings
      : 'VWAP 매매 실제 매매를 끄고 가상 매매로 돌아갑니다 - VWAP 매매의 신규 실전 매수는 하지 않고, 새 매수는 가상으로만 기록합니다.\n' +
        // (Codex VRM live review 10/11) one sentence from the stored exit policy (VRM live / VWAP_LIVE_EXIT_WHEN_OFF)
        vwapRealHoldingsKo(vrmLiveSet(control.vrm, false), offHoldings(control, 'vwap', false).realExit, offHoldings(control, 'vwap', false).dry, control.strategySell?.vwap?.mode?.effective ?? null);
    const restart = 'r003 재시작 후부터 적용됩니다. 미체결 주문이 있으면 정리된 뒤(또는 장 마감 후) 재시작하세요.';
    if (!window.confirm(`VWAP 매매 실제 매매: ${on ? '켬' : '끔'}\n\n${text}\n\n${restart}\n\n바꿀까요?`)) return false;
    if (on && !window.confirm('한 번 더 확인합니다.\n\n실제 계좌로 VWAP 매매 매수 주문이 나갑니다. 켤까요?')) return false;
    let done = false;
    await runMethodWrite(async () => {
      setModeBusy(true);
      try {
        // [2026-12-25] (fixed modes) VWAP off -> real on: the method and its real orders in ONE store (r016 refuses VWAP paper alone)
        const r = await window.api.ctlSet({ ...(on && !vwapOn && vwapMode ? { [VWAP_MODE_KEY]: 'paper' } : {}), [VWAP_LIVE_KEY]: on }, { quick: true });
        const rej = r.data?.rejected?.[VWAP_LIVE_KEY] || r.data?.rejected?.[VWAP_MODE_KEY];
        if (!r.ok || rej) window.alert(`VWAP 매매 실제 주문 설정을 바꾸지 못했습니다: ${rej || r.error || '알 수 없는 오류'}`);
        else {
          bumpHistory();
          done = true;
        }
      } finally {
        setModeBusy(false);
      }
    });
    return done;
  };
  const setVwap = async (on: boolean): Promise<boolean> => {
    if (!vwapMode || on === vwapOn) return false;
    if (methodWriteBusy()) return false;        // (Codex VRM live review 52)
    const text = on
      // (Codex VRM live review 50) only the VWAP method's new buys are paper; VRM live and the real holdings' exits are told apart
      ? vwapPaperOnKo(vrmLiveSet(control.vrm, false), offHoldings(control, 'vwap', false).realExit, offHoldings(control, 'vwap', false).dry,
        control.strategySell?.vwap?.mode?.effective ?? null, strategy ? strategy.effective : null) + '\n\n' +
        VWAP_STEPS.map(([a, b], i) => `${i + 1}. ${a}: ${b}`).join('\n') +
        '\n\n앞선 검증에서 VWAP 위치의 예측력은 확인되지 않았습니다. r003 재시작 후 적용됩니다. 켤까요?'
      : `VWAP 매매를 끕니다. 신규 매수는 하지 않고, ${vwapPaperHoldingsKo(offHoldings(control, 'vwap', false).paperExit)}` +
        (vwapLive?.effective === 'true' ? '\nVWAP 실제 매매도 함께 끕니다.' : '') +
        // (Codex VRM live review 11) the real holdings: one sentence from the stored exit policy
        `\n${vwapRealHoldingsKo(vrmLiveSet(control.vrm, false), offHoldings(control, 'vwap', false).realExit, offHoldings(control, 'vwap', false).dry, control.strategySell?.vwap?.mode?.effective ?? null)}` +
        ' r003 재시작 후 적용됩니다. 끌까요?';
    if (!window.confirm(text)) return false;
    let done = false;
    await runMethodWrite(async () => {
      setModeBusy(true);
      try {
        // the live orders go off with the trade itself (and it starts with them off): nothing stays on out of sight
        const r = await window.api.ctlSet({ ...(vwapLive?.effective === 'true' ? { [VWAP_LIVE_KEY]: false } : {}), [VWAP_MODE_KEY]: on ? 'paper' : 'off' }, { quick: true });
        const rej = r.data?.rejected?.[VWAP_MODE_KEY];
        if (!r.ok || rej) window.alert(`VWAP 매매 설정을 바꾸지 못했습니다: ${rej || r.error || '알 수 없는 오류'}`);
        else {
          bumpHistory();
          done = true;
        }
      } finally {
        setModeBusy(false);
      }
    });
    return done;
  };
  const setServerKind = async (kind: ServerKind, on: boolean): Promise<boolean> => {
    const next = { rules: kind === 'rules' ? on : rulesOn, paper: kind === 'paper' ? on : paperOn };
    const changes = comboChanges(next, { rules: rulesOn, paper: paperOn }, !!ruleBuy);
    if (!changes) return false;
    if (kind === 'rules' && !on && rulePaperOn && rulePaperMode) changes[RULE_PAPER_MODE_KEY] = 'off';
    // [2026-11-25] Edge AI 매매 off: its live orders go off with it (stored too - nothing stays on out of sight)
    // ... and on: it starts with the live orders off too - they are switched on by their own checkbox and its warning only
    if (kind === 'paper' && control.edgeLive?.effective === 'true') changes[EDGE_LIVE_KEY] = false;
    // [2026-12-31] (user) Edge AI on = the 60-tick and the 1 + 3-minute basis together
    if (kind === 'paper' && on && control.barBasis?.edge) Object.assign(changes, EDGE_BOTH_SET);
    const sellMode = autoSellOf(control.autoSell?.effective);
    const text =
      kind === 'rules'
        ? on
          ? '규칙 매매를 켭니다. 규칙 매수 조건을 통과하면 실제 매수 주문을 냅니다.'
          : '규칙 매매를 끕니다. 규칙 매수 조건을 통과해도 신규 매수 주문을 내지 않고(로그만),\n' +
            '이미 보유한 규칙 매매 종목도 팔지 않습니다 (익절 · 손절 · 트레일링 · 당일 청산 모두) - 직접 관리해야 합니다.'
        : on
          ? `Edge AI 매매를 가상으로 켭니다 - 실제 주문 없이 가상 매수 / 매도만 하고 가상 매매 탭에 기록합니다.${control.barBasis?.edge ? `\n판정 봉: ${EDGE_BOTH_KO} 동시` : ''}` +
            (control.edgeLive?.effective === 'true' ? '\n저장돼 있던 Edge AI 실제 매매 설정은 끈 상태로 시작합니다 (켜려면 "실제 매매" 체크).' : '')
          : 'Edge AI 매매를 끕니다. 신규 매수도, 보유분 매도도 하지 않습니다 (가상 · 실전 모두).' +
            (control.edgeLive?.effective === 'true'
              ? '\nEdge AI 실제 매매도 함께 끕니다 - 실전으로 산 보유분은 직접 관리해야 합니다 (손절도 하지 않음).'
              : '');
    const restart = 'r003 재시작 후부터 적용됩니다. 미체결 주문이 있으면 정리된 뒤(또는 장 마감 후) 재시작하세요 - 재시작하면 미체결 주문 추적이 끊깁니다.';
    if (!window.confirm(`${TRADE_KIND_KO[kind]}: ${on ? '켬' : '끔'}\n\n${text}\n\n${restart}\n\n바꿀까요?`)) return false;
    setModeBusy(true);
    try {
      const r = await window.api.ctlSet(changes, { quick: true });
      if (!r.ok) window.alert(`매매 방식을 바꾸지 못했습니다: ${r.error || JSON.stringify(r.data?.rejected || {})}`);
      else return true;
    } finally {
      setModeBusy(false);
    }
    return false;
  };
  const setEdgeLive = async (on: boolean): Promise<boolean> => {
    if (on && modelNotPromoted) {
      window.alert(
        'Edge AI 실제 매매를 켤 수 없습니다.\n\n' +
          (edgeModel ? `현재 모델(${edgeModel.modelId})이 승격 심사를 통과하지 못했습니다 (검증 구간에서 통과 진입의 순손익이 0보다 크지 않음).` : '배포된 Edge AI 모델이 없습니다.') +
          '\n실제 주문은 승격된 모델에서만 나갑니다. 모델은 매일 장 마감 후 다시 심사됩니다.\n가상 매매는 그대로 쓸 수 있습니다.',
      );
      return false;
    }
    if (on && edgeAutoSellMode !== 'all') {
      window.alert('Edge AI 실제 매매는 Edge AI 자동 매도가 "전체 자동"일 때만 켤 수 있습니다 (신규 Edge 매수의 조건).');
      return false;
    }
    const lim = liveLimits;
    const limText = lim
      ? `1회 ${lim.order.effective.toLocaleString('ko-KR')}원 · 동시 ${lim.positions.effective}종목 · 하루 ${lim.entries.effective}회 · 하루 손실 ${lim.loss.effective.toLocaleString('ko-KR')}원에서 중단`
      : '서버 기본 한도';
    const text = on
      ? `${EDGE_LIVE_ON_WARNING.replace(/\n\n켤까요\?$/, '')}\n\n` +
        `한도: ${limText}\n` +
        '주문: 정규장 매수 시간 안 (세부 설정, 기본 09:05~14:50), 매도1호가 지정가 1회 (재주문 없음). 청산: 아래 청산 기준 / 15:20.\n' +
        'Edge 가 산 수량은 Edge 규칙으로만 팔고, 같은 종목의 직접 매수분은 팔지 않습니다. 실전을 끄면(가상 / OFF) 그 보유분은 직접 관리합니다.\n' +
        '켜져 있는 동안 가상 매매는 후보만 기록합니다.'
      : 'Edge AI 실제 매매를 끄고 가상 매매로 돌아갑니다. ' +
        (control.paperLogOnly?.effective === 'true' ? '가상 매수 없이 신호 후보만 기록합니다.' : '실제 주문 없이 가상 매수 / 매도만 기록합니다.') +
        '\n이미 실전으로 산 Edge 보유분은 봇이 팔지 않습니다 (직접 관리 - 손절도 하지 않음).';
    const restart = 'r003 재시작 후부터 적용됩니다. 미체결 주문이 있으면 정리된 뒤(또는 장 마감 후) 재시작하세요.';
    if (!window.confirm(`Edge AI 실제 매매: ${on ? '켬' : '끔'}\n\n${text}\n\n${restart}\n\n바꿀까요?`)) return false;
    if (on && !window.confirm('한 번 더 확인합니다.\n\n실제 계좌로 Edge AI 매수 주문이 나갑니다. 켤까요?')) return false;
    setModeBusy(true);
    try {
      const r = await window.api.ctlSet({ [EDGE_LIVE_KEY]: on }, { quick: true });
      if (!r.ok) window.alert(`Edge AI 실제 주문 설정을 바꾸지 못했습니다: ${r.error || JSON.stringify(r.data?.rejected || {})}`);
      else return true;
    } finally {
      setModeBusy(false);
    }
    return false;
  };
  // [2026-12-11] 규칙 Normal / Extended: off | paper (가상 단독) | live ([2026-12-12] 실전만 - 서버 가상 장부는 새로 사지 않음)
  const setRuleMode = async (variant: RuleVariant, mode: 'off' | 'paper' | 'live'): Promise<boolean> => {
    const rv = control.ruleVariant;
    const variantNow = ruleVariantOf(rv?.effective);
    if (!rv && variant === 'extended') {
      window.alert('서버가 규칙 매매 Extended 설정을 모릅니다 (서버 코드 갱신 후 선택할 수 있습니다).');
      return false;
    }
    if (mode === 'off') {
      const changes: Record<string, string | boolean> = {};
      if (rulesOn && ruleBuy) changes[RULE_BUY_KEY] = false;
      if (rulePaperOn && rulePaperMode) changes[RULE_PAPER_MODE_KEY] = 'off';
      if (!Object.keys(changes).length) return false;
      const msg =
        '규칙 매매를 끕니다. 신규 매수(실전·가상 모두)를 하지 않고,\n' +
        '이미 보유한 규칙 매매 종목도 팔지 않습니다 (익절 · 손절 · 트레일링 · 당일 청산 모두) - 직접 관리해야 합니다.\n\n' +
        'r003 재시작 후부터 적용됩니다. 미체결 주문이 있으면 정리된 뒤(또는 장 마감 후) 재시작하세요.';
      if (!window.confirm(`규칙 매매: 끔\n\n${msg}\n\n바꿀까요?`)) return false;
      setModeBusy(true);
      try {
        const r = await window.api.ctlSet(changes, { quick: true });
        const rej = Object.values(r.data?.rejected || {})[0];
        if (!r.ok || rej) window.alert(`규칙 매매 설정을 바꾸지 못했습니다: ${rej || r.error || '알 수 없는 오류'}`);
        else {
          bumpHistory();
          return true;
        }
      } finally {
        setModeBusy(false);
      }
      return false;
    }
    if (mode === 'paper' && !rulePaperMode) {
      window.alert('서버가 규칙 매매 가상 매매 설정을 모릅니다 (서버 코드 갱신 후 사용할 수 있습니다).');
      return false;
    }
    const wantLive = mode === 'live';
    // [2026-12-25] (fixed modes) real rules never keep the rule paper book on (r016 refuses RULE_PAPER_MODE paper)
    const wantPaper = mode === 'paper';
    const changes: Record<string, string | boolean> = {};
    if (ruleBuy && (ruleBuy.effective === 'true') !== wantLive) changes[RULE_BUY_KEY] = wantLive;
    if (rulePaperMode && (rulePaperMode.effective === 'paper') !== wantPaper) changes[RULE_PAPER_MODE_KEY] = wantPaper ? 'paper' : 'off';
    if (rv && variantNow !== variant) changes[RULE_VARIANT_KEY] = variant;
    if (!Object.keys(changes).length) return false;
    const lines = wantLive
      ? [
          rulesOn
            ? `규칙 매매 실제 매매를 ${RULE_VARIANT_KO[variant]} 조건값으로 바꿉니다.`
            : `규칙 매매를 ${RULE_VARIANT_KO[variant]} 실제 매매로 켭니다. 규칙 매수 조건을 통과하면 실제 계좌로 매수 주문을 냅니다.` +
              (rulePaperMode ? '\n켜져 있는 동안 규칙 가상 매매는 새로 사지 않습니다 (가상 or 실전 하나만 · 이미 열린 가상 보유만 청산).' : ''),
          `${RULE_VARIANT_KO[variant]}: ${RULE_VARIANT_NOTE[variant]}`,
          ...(variant === 'extended' ? ['Extended 는 백테스트 초기값이며 수익성이 검증된 값이 아닙니다.'] : []),
          'r003 재시작 후부터 적용됩니다. 미체결 주문이 있으면 정리된 뒤(또는 장 마감 후) 재시작하세요 - 재시작하면 미체결 주문 추적이 끊깁니다.',
        ]
      : [
          rulesOn
            ? `규칙 매매 실제 매매를 끄고 ${RULE_VARIANT_KO[variant]} 가상 매매로 돌아갑니다 (실제 주문 없음, 실시간 가상 매매만 기록).`
            : `규칙 매매를 ${RULE_VARIANT_KO[variant]} 가상 매매로 켭니다 - 실제 주문 없이 실시간 가상 매수 / 매도만 수행하고 매매결과 탭에 기록합니다.`,
          ...(rulesOn ? ['이미 실전으로 산 규칙 매매 보유분은 봇이 팔지 않습니다 (직접 관리 - 손절도 하지 않음).'] : []),
          `${RULE_VARIANT_KO[variant]}: ${RULE_VARIANT_NOTE[variant]}`,
          ...(variant === 'extended' ? ['Extended 는 백테스트 초기값이며 수익성이 검증된 값이 아닙니다.'] : []),
          'r003 재시작 후부터 적용됩니다.',
        ];
    if (!window.confirm(`규칙 매매 ${RULE_VARIANT_KO[variant]} (${wantLive ? '실제 매매' : '가상 매매'}): 켬\n\n${lines.join('\n\n')}\n\n바꿀까요?`)) return false;
    if (wantLive && !rulesOn && !window.confirm('한 번 더 확인합니다.\n\n실제 계좌로 규칙 매매 매수 주문이 나갑니다. 켤까요?')) return false;
    if (!wantLive && rulesOn && !window.confirm('한 번 더 확인합니다.\n\n실제 매매를 끄면 이미 실전으로 보유 중인 규칙 매매 종목의 자동 매도·손절도 중단됩니다. 가상 매매로 전환할까요?')) return false;
    setModeBusy(true);
    try {
      const r = await window.api.ctlSet(changes, { quick: true });
      const rej = Object.values(r.data?.rejected || {})[0];
      if (!r.ok || rej) window.alert(`규칙 매매 설정을 바꾸지 못했습니다: ${rej || r.error || '알 수 없는 오류'}`);
      else {
        bumpHistory();
        return true;
      }
    } finally {
      setModeBusy(false);
    }
    return false;
  };
  const setUnit = (u: UnitInfo, on: boolean): void => {
    const variant = UNIT_VARIANT[u.key];
    if (variant) return void setRuleMode(variant, on ? u.mode : 'off');
    const edgeM = u.method === 'edge';
    const methodOn = edgeM ? paperOn : vwapOn;
    const methodLiveOn = edgeM ? liveOn : vwapLiveOn;
    const setMethod = (v: boolean) => (edgeM ? setServerKind('paper', v) : setVwap(v));
    const setLive = (v: boolean) => (edgeM ? setEdgeLive(v) : setVwapLive(v));
    void (async () => {
      if (u.mode === 'paper') {
        if (!on) return void (await setMethod(false));
        if (!methodOn) return void (await setMethod(true));
        if (methodLiveOn) await setLive(false);
        return;
      }
      // [2026-12-25] (fixed modes) VWAP real off = VWAP off (VWAP paper alone is refused); VWAP real on from off = one store
      if (!on) return void (await (edgeM ? setLive(false) : setMethod(false)));
      if (!methodOn && !edgeM) return void (await setLive(true));
      if (!methodOn) {
        // [Codex review] two stored steps: say so first - cancelling the second leaves the method on in paper
        if (!window.confirm(`${TRADE_STRATEGY_KO[u.method]}가 꺼져 있습니다.\n\n먼저 이 방식을 켜고(가상 매매로 저장) 이어서 실제 매매를 켭니다.\n실제 매매 확인을 취소하거나 조건이 맞지 않으면 가상 매매로 켜진 상태로 남습니다.\n\n진행할까요?`)) return;
        if (!(await setMethod(true))) return;
      }
      await setLive(true);
    })();
  };
  return {
    setUnit,
    rulesOn,
    rulePaperOn,
    edgeOn: paperOn,
    edgeLiveOn: liveOn,
    vwapOn,
    vwapLiveOn,
    has: { rules: !!ruleBuy, rulePaper: !!rulePaperMode, edge: !!paper && !!strategy, edgeLive: !!edgeLive, vwap: !!vwapMode, vwapLive: !!vwapLive },
    normalMode,
    setServerKind,
    setRuleMode,
    setEdgeLive,
    setVwap,
    setVwapLive,
  };
}
