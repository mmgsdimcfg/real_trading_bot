// [2026-12-31] (user "edge ai 매매는 on/off 로만 설정") the Edge AI plan of a server with learned split exits (r001 EDGE_PAPER_SPLIT_EXIT,
// r044 / g078): paper only, both bases together, nothing to set by hand - the app shows what the server does.

export const EDGE_SPLIT_KEY = 'EDGE_PAPER_SPLIT_EXIT';
export const EDGE_PAPER_TICK_KEY = 'EDGE_PAPER_MAX_TICK_PCT';
const EDGE_TICK_KEY = 'EDGE_MAX_TICK_PCT';
export const EDGE_PLAN_KEYS: string[] = [EDGE_SPLIT_KEY, EDGE_PAPER_TICK_KEY, EDGE_TICK_KEY];

export interface EdgePlanState {
  split: boolean;
  /** a buy needs one tick under this % of the price; null = off */
  tickPct: number | null;
}
/** "세부 설정" of the Edge AI trade while the plan is on: keys its exits do not read, and the live-order limits (paper only) */
const PLAN_UNUSED = /^(EDGE_TIME_EXIT|EDGE_PAPER_EXIT_(TP|SL)_PCT|EDGE_EXIT_(TP_PCT|SL_PCT|HORIZON_MIN)|EDGE_LIVE_.+)$/;
export const edgeKeyUsed = (key: string, planOn: boolean): boolean => !planOn || !PLAN_UNUSED.test(key);

/** one line for the exits of a running book (status split_policy), null = not a plan book */
export function splitRuleText(on: boolean | undefined): string | null {
  return on ? '청산: 학습된 분할 익절 · 손절 (종목 변동성에 비례)' : null;
}

const num = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null);

/** r016 get -> the plan; null = an older server without the key */
export function parseEdgePlan(data: unknown): EdgePlanState | null {
  const values = (data as { values?: Record<string, Record<string, unknown>> } | null)?.values;
  const split = values?.[EDGE_SPLIT_KEY]?.effective;
  if (typeof split !== 'boolean') return null;
  // the server takes the smaller one of the two that are on
  const ticks = [EDGE_PAPER_TICK_KEY, EDGE_TICK_KEY].map((k) => num(values?.[k]?.effective)).filter((x): x is number => x !== null && x > 0);
  return { split, tickPct: ticks.length ? Math.min(...ticks) : null };
}

/** runtime/edge_ai/split_policy.json (server g078): multiples of the symbol's 30-minute movement + what they did in the last 60 days */
export interface EdgeSplitInfo {
  created: string;
  sl1: number;
  sl2: number;
  tp1: number;
  tp2: number;
  arm: number;
  give: number;
  hold: number;
  days: number;
  dateRange: string;
  net: { best: number; normal: number; worst: number } | null;
}

export function parseSplitPolicy(text: string | null | undefined): EdgeSplitInfo | null {
  let d: Record<string, any>;
  try {
    d = JSON.parse(text || '');
  } catch {
    return null;
  }
  const p = d?.policy;
  if (!p || typeof p !== 'object') return null;
  const v = (['sl1', 'sl2', 'tp1', 'tp2', 'arm', 'give', 'hold'] as const).map((k) => num(p[k]));
  if (v.some((x) => x === null || x <= 0)) return null;
  const [sl1, sl2, tp1, tp2, arm, give, hold] = v as number[];
  // the server's own checks (r044 valid_policy): it uses its default for such a file
  if (!(sl1 < sl2 && tp1 < tp2) || sl2 > 10 || tp2 > 20 || arm > 20 || give >= 10 || hold > 400) return null;
  const n = d.net_pct || {};
  const net = num(n.best) !== null && num(n.normal) !== null && num(n.worst) !== null ? { best: n.best, normal: n.normal, worst: n.worst } : null;
  return { created: String(d.created || ''), sl1, sl2, tp1, tp2, arm, give, hold, days: num(d.days) ?? 0, dateRange: String(d.date_range || ''), net };
}

const pct = (v: number): string => `${v > 0 ? '+' : ''}${v.toFixed(2)}%`;
const lv = (mult: number): string => (Math.round(mult * 10) / 10).toFixed(1);

/** the rows of the Edge AI card: [label, text]. Levels are shown for a symbol that usually moves 1 % in 30 minutes */
export function edgePlanRows(plan: EdgePlanState, split: EdgeSplitInfo | null, limits: { order?: number; entries?: number; loss?: number }): [string, string][] {
  const man = (v: number) => `${Math.round(v / 10_000).toLocaleString('ko-KR')}만원`;
  const rows: [string, string][] = [
    ['판정 봉', '60틱봉과 1분봉+3분봉을 동시에 (가상 장부 2개)'],
    ['매수', `학습 모델 점수 상위 신호만 (VWAP · 지표 · 시장 상황 포함)${plan.tickPct ? ` · 1틱이 가격의 ${plan.tickPct}% 미만인 종목만` : ''}`],
  ];
  if (split) {
    rows.push(
      ['익절', `+${lv(split.tp1)}%에 40% -> +${lv(split.tp2)}%에 30% 매도 · 1차 익절 뒤 남은 수량은 본전 아래로 내려가기 전에 매도`],
      ['급등', `+${lv(split.arm)}%를 넘으면 고점을 따라가다 고점에서 -${lv(split.give)}% 내려오면 남은 수량 매도`],
      ['손절', `-${lv(split.sl1)}%에 절반 매도, 반등하면 보유 -> -${lv(split.sl2)}%에 나머지 전부 매도 (최대 -5%)`],
      ['시간', `산 뒤 ${split.hold}분이 지나면 남은 수량 매도`],
    );
  } else rows.push(['청산', '학습 결과 파일을 아직 읽지 못했습니다 (서버 기본 분할 청산 사용)']);
  const { order, entries, loss } = limits;
  if (order && entries) rows.push(['하루 한도', `기준마다 최대 ${man(order)} x ${entries}회${loss ? ' (변동이 큰 종목은 적게)' : ''}${loss ? ` · 보유 종목이 모두 손절돼도 하루 손실이 ${man(loss)} 안팎이 되도록만 매수` : ''}`]);
  return rows;
}

/** what the plan's exits did on the days they were chosen from; null = not known */
export function edgeSplitResultText(s: EdgeSplitInfo | null): string | null {
  if (!s?.net) return null;
  return `좋을 때 ${pct(s.net.best)} · 보통 ${pct(s.net.normal)} · 나쁠 때 ${pct(s.net.worst)}`;
}
