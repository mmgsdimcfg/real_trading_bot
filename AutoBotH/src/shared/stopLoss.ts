// [2026-12-30] (user "각 매매에 손절 on/off 설정가능하도록 수정해") the loss stop of a method: server r001 RULE_ / EDGE_ / VWAP_STOP_LOSS_ON (bool).
// VRM holds its shares in the VWAP book with the VWAP exits, so it shares the VWAP switch. The app only shows / stores the value -
// r003 applies it at its next start.
import type { BasisMethod } from './barBasis';

export type StopMethod = 'rule' | 'edge' | 'vwap';
export const STOP_KEYS: Record<StopMethod, string> = { rule: 'RULE_STOP_LOSS_ON', edge: 'EDGE_STOP_LOSS_ON', vwap: 'VWAP_STOP_LOSS_ON' };
export const ALL_STOP_KEYS: string[] = Object.values(STOP_KEYS);
/** whose switch a method card shows */
export const stopMethodOf = (m: BasisMethod): StopMethod => (m === 'vrm' ? 'vwap' : m);

export interface StopFlag {
  effective: boolean;
  /** the running r003's value (null = not running / an r003 before the key) */
  running: boolean | null;
}
export type StopLossState = Partial<Record<StopMethod, StopFlag>>;

/** r016 get -> the switches; null = an older server without the keys */
export function parseStopLoss(data: unknown): StopLossState | null {
  const values = (data as { values?: Record<string, Record<string, unknown>> } | null)?.values;
  if (!values) return null;
  const out: StopLossState = {};
  for (const m of Object.keys(STOP_KEYS) as StopMethod[]) {
    const v = values[STOP_KEYS[m]];
    if (v && typeof v.effective === 'boolean') out[m] = { effective: v.effective, running: typeof v.running === 'boolean' ? v.running : null };
  }
  return Object.keys(out).length ? out : null;
}

/** the running r003 still uses the other value */
export function stopLossPending(s: StopFlag): boolean {
  const { running } = s;
  return running !== null && running !== s.effective;
}

const KO: Record<StopMethod, string> = { rule: '규칙 매매', edge: 'Edge AI 매매', vwap: 'VWAP 매매와 VRM 매매' };

/** what a click stores and its confirm text */
export function stopLossPlan(m: StopMethod, s: StopFlag): { set: Record<string, boolean>; confirm: string } {
  const restart = 'r003 다음 시작부터 적용됩니다.';
  if (s.effective)
    return {
      set: { [STOP_KEYS[m]]: false },
      confirm:
        `${KO[m]}의 손절을 끕니다. 평소 손절 기준에서는 팔지 않고, 최후 손절선(기본 -5%, 서버 LAST_STOP_LOSS_PCT)에서만 전량 매도합니다. ` +
        '한 종목 손실이 평소보다 커질 수 있습니다.\n\n' +
        '그대로 남는 매도: 익절, 트레일링, 수익 뒤 본전 보호. 시간 청산과 당일 청산은 켜 둔 경우에만 팔며 손실 중에도 팝니다.\n\n' +
        `${restart} 끌까요?`,
    };
  return {
    set: { [STOP_KEYS[m]]: true },
    confirm: `${KO[m]}의 손절을 켭니다. 이미 손절 기준 아래로 내려간 보유분은 적용되는 즉시 팔릴 수 있습니다.\n\n${restart} 켤까요?`,
  };
}
