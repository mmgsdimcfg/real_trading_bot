// [2026-12-20] (user "제어 탭에 VWAP 회복 모멘텀 카드 추가") VWAP 회복 모멘텀 (server r038, paper only) settings for the control
// card: the server keys VRM_*, read with r016 get (effective / running / pending) and saved with r016 set (validate_vrm on the
// server refuses out-of-range values, VRM_MODE live, and VRM_ENABLED true without a stop loss in the VWAP sell settings).
// Quantity / stop / sells are the VWAP trade's paper settings (no keys here).

export const VRM_ENABLED_KEY = 'VRM_ENABLED';

export const VRM_FIELDS = ['gapMin', 'gapMax', 'rsiMin', 'rsiMax', 'start', 'end', 'cooldown', 'maxBuys', 'stale'] as const;
export type VrmField = (typeof VRM_FIELDS)[number];

export const VRM_KEYS: Record<VrmField, string> = {
  gapMin: 'VRM_VWAP_GAP_MIN',
  gapMax: 'VRM_VWAP_GAP_MAX',
  rsiMin: 'VRM_RSI_MIN',
  rsiMax: 'VRM_RSI_MAX',
  start: 'VRM_START',
  end: 'VRM_END',
  cooldown: 'VRM_COOLDOWN_MIN',
  maxBuys: 'VRM_MAX_BUYS_PER_SYMBOL',
  stale: 'VRM_BAR_STALE_SECONDS',
};
export const VRM_ALL_KEYS = [VRM_ENABLED_KEY, ...VRM_FIELDS.map((f) => VRM_KEYS[f])];

export const VRM_LAB: Record<VrmField, string> = {
  gapMin: 'VWAP 이격 하한',
  gapMax: 'VWAP 이격 상한',
  rsiMin: 'RSI 하한',
  rsiMax: 'RSI 상한',
  start: '매수 시작',
  end: '매수 끝',
  cooldown: '재진입 대기',
  maxBuys: '종목당 하루',
  stale: '봉 지연 허용',
};
export const VRM_UNIT: Record<VrmField, string> = {
  gapMin: '%', gapMax: '%', rsiMin: '', rsiMax: '', start: '', end: '', cooldown: '분', maxBuys: '회', stale: '초',
};
/** the server's ranges (r016 VRM_RANGES / VRM_WINDOW) - the server checks again */
export const VRM_RANGE: Record<VrmField, [number, number]> = {
  gapMin: [-5, 5],
  gapMax: [-5, 10],
  rsiMin: [0, 100],
  rsiMax: [0, 100],
  start: [905, 1520],
  end: [905, 1520],
  cooldown: [0, 390],
  maxBuys: [1, 20],
  stale: [10, 600],
};
const INT_FIELDS: VrmField[] = ['cooldown', 'maxBuys', 'stale'];
const TIME_FIELDS: VrmField[] = ['start', 'end'];
/** the user's defaults (2026-12-20 spec) - shown in the titles */
export const VRM_DEFAULTS: Record<VrmField, string> = {
  gapMin: '-0.15', gapMax: '1.5', rsiMin: '55', rsiMax: '75', start: '0905', end: '1430', cooldown: '30', maxBuys: '2', stale: '90',
};

export interface VrmValue {
  effective: string;
  /** the running r003's value (null = not running / started before the key existed) */
  running: string | null;
  pending: boolean;
}
export interface VrmState {
  enabled: { effective: boolean; running: boolean | null; pending: boolean };
  fields: Record<VrmField, VrmValue>;
  /** (Codex card review 3) the last read failed: these are older values - the card locks until a read succeeds */
  stale?: boolean;
}

const text = (v: unknown): string => (typeof v === 'number' ? String(v) : typeof v === 'string' ? v : '');

/** r016 get -> the card's state; null = an older server without the keys */
export function parseVrm(data: unknown): VrmState | null {
  const values = (data as { values?: Record<string, Record<string, unknown>> } | null)?.values;
  const en = values?.[VRM_ENABLED_KEY];
  if (!en || typeof en.effective !== 'boolean') return null;
  const fields = {} as Record<VrmField, VrmValue>;
  for (const f of VRM_FIELDS) {
    const v = values?.[VRM_KEYS[f]];
    if (!v) return null;
    // times as "HHMM" whatever the server stored ("0905", "09:05" or the int 905), so equal values never look changed
    const norm = (x: unknown) => (TIME_FIELDS.includes(f) ? (vrmTime(text(x)) ?? text(x)) : text(x));
    fields[f] = { effective: norm(v.effective), running: v.running === null || v.running === undefined ? null : norm(v.running), pending: !!v.pending };
  }
  return { enabled: { effective: en.effective, running: typeof en.running === 'boolean' ? en.running : null, pending: !!en.pending }, fields };
}

/** "0905" / "09:05" -> "0905"; null = not a time */
export function vrmTime(raw: string): string | null {
  const m = /^\s*(\d{1,2}):?(\d{2})\s*$/.exec(raw);
  if (!m) return null;
  const h = Number(m[1]);
  const mi = Number(m[2]);
  if (h > 23 || mi > 59) return null;
  return `${String(h).padStart(2, '0')}${String(mi).padStart(2, '0')}`;
}
export const vrmTimeKo = (v: string): string => (/^\d{4}$/.test(v) ? `${v.slice(0, 2)}:${v.slice(2)}` : v);

/** one input -> the value to save (number, or "HHMM" for the times); null = invalid */
export function vrmInput(f: VrmField, raw: string): number | string | null {
  const [lo, hi] = VRM_RANGE[f];
  if (TIME_FIELDS.includes(f)) {
    const t = vrmTime(raw);
    return t !== null && Number(t) >= lo && Number(t) <= hi ? t : null;
  }
  const s = raw.trim();
  if (!/^-?\d+(\.\d+)?(e[-+]?\d+)?$/i.test(s)) return null; // (Codex card review 2) the server's 1e-7 reads back as "1e-7"
  const n = Number(s);
  if (!Number.isFinite(n) || n < lo || n > hi) return null;
  if (INT_FIELDS.includes(f) && !Number.isInteger(n)) return null;
  return n;
}

/** every field valid and the pairs in order -> null; else the reason in Korean */
export function vrmError(vals: Record<VrmField, number | string | null>): string | null {
  const bad = VRM_FIELDS.filter((f) => vals[f] === null);
  if (bad.length) return `${bad.map((f) => VRM_LAB[f]).join(', ')} 값 확인`;
  if ((vals.gapMin as number) > (vals.gapMax as number)) return 'VWAP 이격 하한이 상한보다 큽니다';
  if ((vals.rsiMin as number) > (vals.rsiMax as number)) return 'RSI 하한이 상한보다 큽니다';
  if (String(vals.start) >= String(vals.end)) return '매수 시작이 끝보다 늦거나 같습니다';
  return null;
}

/** two server values of one field the same (numbers by value: "55" = "55.0") */
export function vrmSame(f: VrmField, a: string, b: string): boolean {
  if (TIME_FIELDS.includes(f)) return (vrmTime(a) ?? a) === (vrmTime(b) ?? b);
  return a.trim() !== '' && b.trim() !== '' && Number(a) === Number(b) ? true : a === b;
}
/** the fields whose running value differs or that the server marks pending (running unknown counts when pending) */
export function vrmPendingFields(state: VrmState): VrmField[] {
  return VRM_FIELDS.filter((f) => {
    const x = state.fields[f];
    return x.pending || (x.running !== null && !vrmSame(f, x.running, x.effective));
  });
}

/** the r016 set changes of the fields that differ from the server's effective values */
export function vrmChanges(state: VrmState, vals: Record<VrmField, number | string | null>): Record<string, number | string> {
  const out: Record<string, number | string> = {};
  for (const f of VRM_FIELDS) {
    const v = vals[f];
    if (v === null) continue;
    const cur = state.fields[f].effective;
    const same = TIME_FIELDS.includes(f) ? cur.replace(':', '') === v : Number(cur) === v;
    if (!same) out[VRM_KEYS[f]] = v;
  }
  return out;
}

/** the value as the card shows it */
export function vrmShow(f: VrmField, v: string): string {
  if (TIME_FIELDS.includes(f)) return vrmTimeKo(v.replace(':', ''));
  const n = Number(v);
  if (!Number.isFinite(n)) return v;
  if (f === 'gapMin' || f === 'gapMax') return `${n > 0 ? '+' : ''}${n}%`;
  return `${n}${VRM_UNIT[f]}`;
}

export const VRM_ON_WARNING =
  'VWAP 회복 모멘텀 가상 매매를 켭니다 (실제 주문 없음).\n\n' +
  '수량 · 손절 · 매도는 VWAP 매매의 가상 설정을 그대로 씁니다. VWAP 매도 설정에 손절이 없으면 서버가 거절합니다.\n\n' +
  '참고: 7~12월 전 기간 백테스트는 거래당 평균 -0.62%, 승률 19%로 음수였습니다 (2026-12-20).\n\n' +
  'r003 재시작 후 적용됩니다. 켤까요?';
