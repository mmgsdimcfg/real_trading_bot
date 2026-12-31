// [2026-12-25] (user dual-basis-swing-20261225 step 2) per-method bar bases: server r001 <M>_BASIS_1M / <M>_BASIS_60T (bool).
// Without them in the live overrides the server computes them from the older <M>_BAR_BASIS; r016 stores a switch as the pair
// + <M>_BAR_BASIS, and refuses both on (until that method's dual runners: Edge step 3, VWAP / VRM step 4, rules step 5) and both off
// (the method switch turns a method off). The app only shows / stores - r003 applies it at its next start.

export type BasisMethod = 'rule' | 'edge' | 'vwap' | 'vrm';
export type BasisSide = 'm1' | 't60';

const PREFIX: Record<BasisMethod, string> = { rule: 'RULE', edge: 'EDGE', vwap: 'VWAP', vrm: 'VRM' };
export const BASIS_METHODS: BasisMethod[] = ['rule', 'edge', 'vwap', 'vrm'];

export function basisKeys(m: BasisMethod): Record<BasisSide, string> {
  return { m1: `${PREFIX[m]}_BASIS_1M`, t60: `${PREFIX[m]}_BASIS_60T` };
}
export const ALL_BASIS_KEYS: string[] = BASIS_METHODS.flatMap((m) => Object.values(basisKeys(m)));

/** methods whose two runners exist (server r001 _BASIS_DUAL_READY) - both bases on is refused until then */
export const BASIS_DUAL_READY: BasisMethod[] = ['edge'];   // [2026-12-25] step 3: Edge AI paper (two runners / books)
/** the plan step that brings both bases at once to a method */
export const BASIS_DUAL_STEP: Record<BasisMethod, string> = { edge: '3단계', vwap: '4단계', vrm: '4단계', rule: '5단계' };
export const BASIS_KO: Record<BasisSide, string> = { m1: '1분봉', t60: '60틱봉' };
/** [2026-12-31] (user) Edge AI: on = both bases, there is nothing to choose */
export const EDGE_BOTH_KO = '60틱봉 + 1분·3분봉';
export const EDGE_BOTH_SET: Record<string, boolean> = { EDGE_BASIS_1M: true, EDGE_BASIS_60T: true };

export interface BasisFlag {
  effective: boolean;
  /** the running r003's value (null = not running / an r003 before the keys) */
  running: boolean | null;
  pending: boolean;
}
export type BasisState = Record<BasisSide, BasisFlag>;
export type BarBasisState = Partial<Record<BasisMethod, BasisState>>;

const flag = (v: Record<string, unknown> | undefined): BasisFlag | null => {
  if (!v || typeof v.effective !== 'boolean') return null;
  return { effective: v.effective, running: typeof v.running === 'boolean' ? v.running : null, pending: !!v.pending };
};

/** r016 get -> the per-method bases; null = an older server without the keys */
export function parseBarBasis(data: unknown): BarBasisState | null {
  const values = (data as { values?: Record<string, Record<string, unknown>> } | null)?.values;
  if (!values) return null;
  const out: BarBasisState = {};
  for (const m of BASIS_METHODS) {
    const k = basisKeys(m);
    const m1 = flag(values[k.m1]);
    const t60 = flag(values[k.t60]);
    if (m1 && t60) out[m] = { m1, t60 };
  }
  return Object.keys(out).length ? out : null;
}

/** "1분봉" / "60틱봉" / "1분봉 + 60틱봉" / "-" */
export function basisLabel(s: BasisState, which: 'effective' | 'running'): string | null {
  const on = (['m1', 't60'] as BasisSide[]).filter((side) => (which === 'effective' ? s[side].effective : s[side].running) === true);
  if (which === 'running' && s.m1.running === null && s.t60.running === null) return null;
  return on.length ? on.map((side) => BASIS_KO[side]).join(' + ') : '-';
}

export type BasisPlan = { refuse: string } | { set: Record<string, boolean>; confirm: string };

const LIVE: Record<BasisMethod, boolean> = { rule: true, edge: false, vwap: true, vrm: true };
const METHOD_KO: Record<BasisMethod, string> = { rule: '규칙 매매', edge: 'Edge AI 매매', vwap: 'VWAP 매매', vrm: 'VRM 매매' };

/** what a click on one basis checkbox stores (and its confirm text), or why it is refused */
export function basisClickPlan(m: BasisMethod, s: BasisState, side: BasisSide): BasisPlan {
  const other: BasisSide = side === 'm1' ? 't60' : 'm1';
  const k = basisKeys(m);
  const on = s[side].effective;
  const otherOn = s[other].effective;
  const where = LIVE[m] ? '실전 매수 판정' : '가상 매수 판정';
  const restart = 'r003 다음 시작부터 적용됩니다.';
  if (on) {
    if (!otherOn) return { refuse: `${METHOD_KO[m]}는 판정 봉이 하나는 켜져 있어야 합니다. 방식을 끄려면 자동매매 스위치를 끄세요.` };
    return {
      set: { [k[side]]: false, [k[other]]: true },
      confirm: `${METHOD_KO[m]} ${BASIS_KO[side]} 기준을 끄고 ${BASIS_KO[other]} 기준만 씁니다 (${where}). ${restart} 바꿀까요?`,
    };
  }
  if (otherOn && !BASIS_DUAL_READY.includes(m)) {
    return {
      set: { [k[side]]: true, [k[other]]: false },
      confirm: `${METHOD_KO[m]} ${where} 기준을 ${BASIS_KO[other]} -> ${BASIS_KO[side]} 로 바꿉니다 (${BASIS_KO[other]} 끔).\n\n`
        + `두 기준 동시 매매는 ${BASIS_DUAL_STEP[m]} 이후 열립니다. ${restart} 바꿀까요?`,
    };
  }
  return {
    set: { [k[side]]: true, [k[other]]: otherOn },
    confirm: `${METHOD_KO[m]} ${BASIS_KO[side]} 기준을 켭니다${otherOn ? ` (${BASIS_KO[other]} 와 함께)` : ''} (${where}). ${restart} 바꿀까요?`,
  };
}
