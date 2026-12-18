/*
 * Update log
 * - [2026-12-18] type=feat - (user 2026-12-18: "사유로 표시되는 소스코드 정의값 아래에 어떤 것인지 설명, 더블클릭하면 그 값을 설정하는
 *   메뉴로") a trade's reason code -> a Korean description and the setting(s) that decide it: an r001 key (설정 > 고급: 전체 설정값)
 *   or a field of the adaptive exit engine of the method (설정 > 고급: 적응형 청산 엔진, r001 {EXIT|EDGE_EXIT|VWAP_EXIT}_ENGINE_CONFIG).
 *   Explicit rules for the side strategies (r003 _edge_live_manage), the adaptive engine (r027 ADAPTIVE_<r024 intent>), the rule
 *   trade's common bounds (r006 COMMON_*); the rest falls back to the sell condition list (r016 conditions: title / description /
 *   defines) and to reasonKo. Pure functions (unit-tested)
 */

import { condKeyOf, sellReasonToCond } from './mapping';
import { reasonKo } from './reasonKo';
import type { ConditionsDoc } from './types';

export type ReasonStrategy = 'rule' | 'edge' | 'vwap';

/** a setting the reason depends on */
export type SettingTarget = { kind: 'key'; key: string } | { kind: 'engine'; strategy: ReasonStrategy; field: string };

export interface ReasonDoc {
  /** Korean description (one line) */
  text: string;
  /** settings that decide this reason, most relevant first (may be empty) */
  targets: SettingTarget[];
}

const STRAT_KO: Record<ReasonStrategy, string> = { rule: '규칙 매매', edge: 'Edge AI', vwap: 'VWAP' };
const PREFIX: Record<ReasonStrategy, string> = { rule: 'RULE', edge: 'EDGE', vwap: 'VWAP' };

const key = (k: string): SettingTarget => ({ kind: 'key', key: k });
const eng = (strategy: ReasonStrategy, field: string): SettingTarget => ({ kind: 'engine', strategy, field });

/** label of a target for tooltips: the r001 key, or "VWAP_EXIT_ENGINE_CONFIG.trail_arm_pct" */
export function targetLabel(t: SettingTarget): string {
  return t.kind === 'key' ? t.key : `${ENGINE_DICT_KEY[t.strategy]}.${t.field}`;
}

export const ENGINE_DICT_KEY: Record<ReasonStrategy, string> = {
  rule: 'EXIT_ENGINE_CONFIG',
  edge: 'EDGE_EXIT_ENGINE_CONFIG',
  vwap: 'VWAP_EXIT_ENGINE_CONFIG',
};

/** the adaptive engine's reason inside ADAPTIVE_<...> (r024 ExitIntent.reason) */
function adaptiveDoc(inner: string, st: ReasonStrategy): ReasonDoc {
  const P = PREFIX[st];
  const who = `${STRAT_KO[st]} 적응형 청산`;
  let m = /^TP(\d)_(NORMAL|SURGE)_([\d.]+)PCT/.exec(inner);
  if (m)
    return {
      text: `${who} 익절 ${m[1]}단계 - ${m[2] === 'SURGE' ? '급등' : '일반'} 구간 수익률 +${m[3]}% 도달, 보유 수량 일부(40/30/30%) 지정가 매도`,
      targets: [key(`${P}_ADAPTIVE_TP_${m[2]}_${m[1]}_PCT`)],
    };
  if (/^TRAIL_A_UPPER_LIMIT_BREAK/.test(inner))
    return { text: `${who} 트레일링 1단계 - 상한가가 풀려 고점 대비 되돌림 매도 (일부)`, targets: [eng(st, 'trail_arm_pct'), eng(st, 'w1_base'), eng(st, 'stage_a_ratio')] };
  if (/^TRAIL_A/.test(inner))
    return {
      text: `${who} 트레일링 1단계 - 고점 수익률이 시작값을 넘은 뒤 1단계 폭만큼 되돌려 일부 매도`,
      targets: [eng(st, 'trail_arm_pct'), eng(st, 'w1_base'), eng(st, 'stage_a_ratio')],
    };
  if (/^TRAIL_B/.test(inner))
    return { text: `${who} 트레일링 2단계 - 고점 대비 2단계 폭만큼 되돌려 남은 수량 전량 매도`, targets: [eng(st, 'w2_base'), eng(st, 'trail_arm_pct')] };
  m = /^STOP_(INITIAL|BREAKEVEN|REGIME|AI)_([+-]?[\d.]+)PCT/.exec(inner);
  if (m) {
    const pct = `${m[2]}%`;
    if (m[1] === 'INITIAL')
      return {
        text: `${who} 초기 손절 - 손절선(수익률 ${pct}) 이탈. 폭 = ATR × 배수를 최소~최대 %로 자른 값`,
        targets: [key(`${P}_ADAPTIVE_SL_MIN_PCT`), key(`${P}_ADAPTIVE_SL_MAX_PCT`), eng(st, 'sl_atr_mult')],
      };
    if (m[1] === 'BREAKEVEN')
      return {
        text: `${who} 본전 손절 - 고점 수익률이 본전 손절 시작값에 닿은 뒤 본전선(수익률 ${pct}) 아래로 내려옴`,
        targets: [eng(st, 'be_arm_pct'), eng(st, 'be_floor_pct'), eng(st, 'be_confirm_s')],
      };
    if (m[1] === 'REGIME')
      return {
        text: `${who} 구간 전환 손절 - 급등 → 일반 전환 때 올린 손절선(수익률 ${pct}) 이탈`,
        targets: [eng(st, 'regime_tighten_peak_min_pct'), eng(st, 'regime_tighten_floor_pct')],
      };
    return { text: `${who} AI 손절 - Edge AI 보정으로 올린 손절선(수익률 ${pct}) 이탈`, targets: [eng(st, 'ai_mode'), eng(st, 'ai_min_conf')] };
  }
  m = /^TIME_STOP_(\d+)MIN/.exec(inner);
  if (m)
    return {
      text: `${who} 시간 청산 - ${m[1]}분 동안 고점 수익률이 기준에 못 미쳐 정리 (0 = 끔)`,
      targets: st === 'vwap' ? [key('VWAP_ADAPTIVE_TIME_STOP_MIN'), eng(st, 'time_stop_peak_max_pct')] : [eng(st, 'time_stop_min'), eng(st, 'time_stop_peak_max_pct'), eng(st, 'time_stop_pnl_max_pct')],
    };
  m = /^MAX_HOLD_(\d+)MIN/.exec(inner);
  if (m)
    return {
      text: `${who} 최대 보유 - 트레일링이 켜지지 않은 채 ${m[1]}분이 지나 정리 (0 = 끔)`,
      targets: st === 'vwap' ? [key('VWAP_ADAPTIVE_MAX_HOLD_MIN')] : [eng(st, 'max_hold_min')],
    };
  if (/^FORCE_EXIT/.test(inner)) return { text: `${who} 장 마감 강제 청산`, targets: [eng(st, 'force_start'), eng(st, 'force_market')] };
  m = /^(\w+?)_RESUME/.exec(inner);
  if (m) {
    const d = adaptiveDoc(m[1] === 'STOP' ? 'STOP_INITIAL_0PCT' : m[1], st);
    return { text: `${who} - 재시작 전에 내던 청산(${m[1]})을 이어서 냄`, targets: d.targets };
  }
  return { text: `${who} 매도`, targets: [eng(st, 'trail_arm_pct')] };
}

/**
 * Korean description + the settings of one trade reason. strategy = the trade's method (shared/strategy strategyOfTrade).
 * conds: the sell condition list (r016 conditions) for codes without an explicit rule. null when nothing is known.
 */
export function reasonDoc(reason: string | undefined, strategy: ReasonStrategy = 'rule', conds?: Pick<ConditionsDoc, 'sell'> | null): ReasonDoc | null {
  const s = String(reason || '').trim().replace(/^reason=/, '').split(/[\s|]/)[0];
  if (!s) return null;
  let m = /^(VWAP|EDGE)_(TP|SL|TIME|CLOSE|NET_STOP)_([\d.]+)(PCT|MIN)?/.exec(s);
  if (m) {
    const st: ReasonStrategy = m[1] === 'VWAP' ? 'vwap' : 'edge';
    const who = STRAT_KO[st];
    const base = st === 'vwap' ? 'VWAP_TRADE' : 'EDGE_EXIT';
    switch (m[2]) {
      case 'TP':
        return { text: `${who} 추가 익절 - 수익률 +${m[3]}% 도달 (0 = 미적용)`, targets: [key(`${base}_TP_PCT`)] };
      case 'SL':
        return { text: `${who} 추가 손절 - 수익률 -${m[3]}% 이탈 (0 = 미적용)`, targets: [key(`${base}_SL_PCT`)] };
      case 'TIME':
        return { text: `${who} 보유 시간 상한 - ${m[3]}분 보유 (0 = 미적용)`, targets: [key(st === 'vwap' ? 'VWAP_TRADE_HORIZON_MIN' : 'EDGE_EXIT_HORIZON_MIN')] };
      case 'CLOSE':
        return { text: `${who} 당일 청산 - ${m[3].slice(0, 2)}:${m[3].slice(2, 4)} 장 마감 전 보유분 정리`, targets: [key(`${PREFIX[st]}_DAY_CLOSE_ENABLED`)] };
      default:
        return {
          text: `${who} 순손익 손절 - 매도 방식이 손절만(stop_only)일 때 비용 포함 순손익 -${m[3]}% 이탈`,
          targets: [key('AUTO_SELL_STOP_NET_PCT'), key(`${PREFIX[st]}_AUTO_SELL_MODE`)],
        };
    }
  }
  m = /^ADAPTIVE_(.+)$/.exec(s);
  if (m) return adaptiveDoc(m[1], strategy);
  m = /^COMMON_(SL|TP|TIME)_([\d.]+)(PCT|MIN)/.exec(s);
  if (m) {
    const t = { SL: `추가 손절 - 수익률 -${m[2]}% 이탈`, TP: `추가 익절 - 수익률 +${m[2]}% 도달`, TIME: `보유 시간 상한 - ${m[2]}분` }[m[1] as 'SL' | 'TP' | 'TIME'];
    return { text: `규칙 매매 ${t} (0 = 미적용)`, targets: [key(m[1] === 'TIME' ? 'RULE_EXIT_HORIZON_MIN' : `RULE_EXIT_${m[1]}_PCT`)] };
  }
  m = /^NET_STOP_LOSS_([\d.]+)PCT/.exec(s);
  if (m) return { text: `순손익 손절 - 매도 방식이 손절만(stop_only)일 때 비용 포함 순손익 -${m[1]}% 이탈`, targets: [key('AUTO_SELL_STOP_NET_PCT'), key('AUTO_SELL_MODE')] };
  if (/^(REGULAR_CLOSE_SESSION_FORCE_CLOSE_ALL|NXT_CLOSE)/.test(s))
    return { text: '당일 청산 - 장 마감 전 보유분 정리', targets: [key('DAY_CLOSE_ENABLED')] };
  // the rule trade's sell conditions: the condition's title / description and the keys it reads
  const cond = sellReasonToCond(s);
  const c = cond && conds?.sell?.find((x) => condKeyOf(x.no) === cond);
  if (c) {
    const desc = String(c.description || '').split(/(?<=[.!?。])\s|\n/)[0].trim();
    return { text: [c.title, desc].filter(Boolean).join(' - '), targets: (c.defines || []).map(key) };
  }
  const ko = reasonKo(s);
  return ko && ko !== s ? { text: ko, targets: [] } : null;
}
