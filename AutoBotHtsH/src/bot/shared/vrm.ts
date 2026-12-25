// [2026-12-20] (user "제어 탭에 VWAP 회복 모멘텀 카드 추가") VWAP 회복 모멘텀 (server r038, paper only) settings for the control
// card: the server keys VRM_*, read with r016 get (effective / running / pending) and saved with r016 set (validate_vrm on the
// server refuses out-of-range values, VRM_MODE live, and VRM_ENABLED true without a stop loss in the VWAP sell settings).
// Quantity / stop / sells are the VWAP trade's paper settings (no keys here).
// [2026-12-20] (user "다른 것과 같이 on/off 설정과, 실전매매 항목도 추가", decision: the VWAP live limits shared) VRM_MODE paper | live:
// live = real orders through the VWAP live book / limits / exits (r003 _vrm_live_try_buy); the board card (vrmBoard) shows it.

export const VRM_ENABLED_KEY = 'VRM_ENABLED';
export const VRM_MODE_KEY = 'VRM_MODE';
export type VrmMode = 'paper' | 'live';

// [2026-12-25] (user "VRM E7 실전 반영") spreadMax / wickMax: the 60-tick entry quality caps (server r041 entry_quality, 0 = off)
export const VRM_FIELDS = ['gapMin', 'gapMax', 'rsiMin', 'rsiMax', 'start', 'end', 'cooldown', 'maxBuys', 'stale', 'spreadMax', 'wickMax'] as const;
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
  spreadMax: 'VRM_MAX_SPREAD_PCT',
  wickMax: 'VRM_MAX_UPPER_WICK',
};
export const VRM_ALL_KEYS = [VRM_ENABLED_KEY, VRM_MODE_KEY, ...VRM_FIELDS.map((f) => VRM_KEYS[f])];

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
  spreadMax: '호가 스프레드 상한',
  wickMax: '윗꼬리 비율 상한',
};
export const VRM_UNIT: Record<VrmField, string> = {
  gapMin: '%', gapMax: '%', rsiMin: '', rsiMax: '', start: '', end: '', cooldown: '분', maxBuys: '회', stale: '초', spreadMax: '%', wickMax: '',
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
  spreadMax: [0, 5],
  wickMax: [0, 1],
};
const INT_FIELDS: VrmField[] = ['cooldown', 'maxBuys', 'stale'];
const TIME_FIELDS: VrmField[] = ['start', 'end'];
const OPTIONAL_FIELDS: VrmField[] = ['spreadMax', 'wickMax'];
/** the user's defaults (2026-12-20 spec) - shown in the titles */
export const VRM_DEFAULTS: Record<VrmField, string> = {
  gapMin: '-0.15', gapMax: '1.5', rsiMin: '55', rsiMax: '75', start: '0905', end: '1430', cooldown: '30', maxBuys: '2', stale: '90', spreadMax: '0.15', wickMax: '0.35',
};

export interface VrmValue {
  effective: string;
  /** [2026-12-25] (agy P3) the server does not have the key (an older server): shown as 0, not editable, never sent */
  absent?: boolean;
  /** the running r003's value (null = not running / started before the key existed) */
  running: string | null;
  pending: boolean;
}
export interface VrmState {
  enabled: { effective: boolean; running: boolean | null; pending: boolean };
  /** [2026-12-20] VRM_MODE (a missing key reads as paper). invalid = a stored value that is not exactly 'paper' / 'live'
   *  (Codex live review 5: r003 / r038 take only the exact strings - such a value buys nothing, neither paper nor live) */
  mode: { effective: VrmMode; running: VrmMode | null; pending: boolean; invalid?: boolean };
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
    if (!v) {
      // [2026-12-25] a server before the E7 keys: they read as 0 (off) - the card stays; the rest are required
      if (OPTIONAL_FIELDS.includes(f)) {
        fields[f] = { effective: '0', running: null, pending: false, absent: true };
        continue;
      }
      return null;
    }
    // times as "HHMM" whatever the server stored ("0905", "09:05" or the int 905), so equal values never look changed
    const norm = (x: unknown) => (TIME_FIELDS.includes(f) ? (vrmTime(text(x)) ?? text(x)) : text(x));
    fields[f] = { effective: norm(v.effective), running: v.running === null || v.running === undefined ? null : norm(v.running), pending: !!v.pending };
  }
  const md = values?.[VRM_MODE_KEY];
  const modeOf = (x: unknown): VrmMode => (x === 'live' ? 'live' : 'paper');
  const mode = {
    effective: modeOf(md?.effective),
    running: md && (md.running === 'live' || md.running === 'paper') ? modeOf(md.running) : null,
    pending: !!md?.pending,
    // (Codex live review 6) a key the server sent with null (r001 VRM_MODE = None) is invalid too - only a missing key is paper
    invalid: !!md && md.effective !== 'live' && md.effective !== 'paper',
  };
  return { enabled: { effective: en.effective, running: typeof en.running === 'boolean' ? en.running : null, pending: !!en.pending }, mode, fields };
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
  // (Codex VRM live review 49) stale settings: older stored / running values - no "재시작 후 적용" claim
  if (state.stale) return [];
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
    if (v === null || state.fields[f].absent) continue;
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
  // (Codex VRM live review 25) no new real buys; real holdings bought earlier keep the VWAP live book's exits
  'VRM 가상 매매를 켭니다 - 이 방식의 신규 매수는 가상으로만 기록합니다 (실제 매수 주문 없음). ' +
  '이전에 실전으로 산 보유분은 VWAP 실전 장부의 청산 설정대로 처리됩니다.\n\n' +
  '수량 · 손절 · 매도는 VWAP 매매의 가상 설정을 그대로 씁니다. VWAP 매도 설정에 손절이 없으면 서버가 거절합니다.\n\n' +
  '참고: 7~12월 전 기간 백테스트는 거래당 평균 -0.62%, 승률 19%로 음수였습니다 (2026-12-20).\n\n' +
  'r003 재시작 후 적용됩니다. 켤까요?';

// ---- [2026-12-20] the board card (자동매매 켜짐 / 꺼짐, 매매 가상 / 실전) -------------------------------------------------------
export type VrmRun = 'off' | 'paper' | 'live' | 'live_refused' | 'unknown' | 'loading';
const RUN_KO: Record<VrmRun, string> = { off: '꺼짐', paper: '가상 매매', live: '실전 매매', live_refused: '실전 (신규 매수 없음)', unknown: '확인 안 됨', loading: '확인 중' };
/** r003 live_orders.vrm_refused in words */
export const vrmRefusedKo = (why: string | undefined): string =>
  why === 'dry_run' ? 'dry-run 실행' : why === 'fills_ledger' ? '체결 장부 없음 / 손상'
    : why === 'config' ? 'normal 모드 / VWAP 자동 매도 all / VWAP 실전 한도 / 손절 설정' : why === 'off' ? '설정 꺼짐'
      : why === 'runner' ? 'VRM 러너 시작 실패 (로그 확인)'
        : why === 'record' ? '신호 / 거래 기록 파일 읽기 / 쓰기 실패 - 오늘 실전 신규 매수 멈춤 (vrm_signals / vrm_paper 기록, 로그 확인)' : '실전 조건';
export interface VrmLiveOrders { vrm?: boolean; vrm_refused?: string }
export interface VrmBoard {
  tone: 'live' | 'paper' | 'off';
  run: VrmRun;
  eyebrow: string;
  headline: string;
  sub: string;
  /** the stored switches differ from what the running bot does (or the server marks them pending) */
  pending: boolean;
  /** the stored switches (the controls show them) */
  on: boolean;
  mode: VrmMode;
}
/** (Codex VRM live review 29) what r003 _vrm_live_config_ok / r038 check before VRM live buys (a stopped bot cannot promise them) */
export const VRM_LIVE_CONDITIONS_KO = 'normal 모드 · VWAP 자동 매도 전체 · VWAP 실전 한도 · 손절 설정 · 오늘 기록 실패 중단 없음';

/** the banner of the VRM board card: the running bot's mode (its running values + live_orders.vrm), the stored one after a restart.
 *  nextDry = the dry-run of the next start (status.desired.dry_run) when stopped, of the running run (status.dry_run) while it runs
 *  botRunning null = not known yet; liveOrders = status.snapshot.live_orders while it runs, status.last_run.live_orders when stopped */
export function vrmBoard(st: VrmState, botRunning: boolean | null, liveOrders?: VrmLiveOrders | null, nextDry = false,
  sellMode: string | null = null, strategyMode: string | null = null): VrmBoard {
  // (Codex VRM live review 26) the stored VWAP sell mode (VWAP_AUTO_SELL_MODE): r003 _vrm_live_config_ok turns the real orders on
  // only with 'all' - 'off' / 'stop_only' refuse them at the next start (null = not read: nothing claimed)
  const sellRefuses = sellMode === 'off' || sellMode === 'stop_only';
  // (Codex VRM live review 29) the stored TRADING_STRATEGY_MODE: r003 _vrm_live_config_ok orders only in 'normal' (null = not read)
  const modeRefuses = strategyMode !== null && strategyMode !== 'normal';
  const on = st.enabled.effective;
  const mode = st.mode.effective;
  // (Codex live review 7) a stored VRM_MODE that is not exactly paper / live buys nothing after a restart: never told as paper
  const stored: VrmRun = on ? (st.mode.invalid ? 'unknown' : mode) : 'off';
  let run: VrmRun;
  if (botRunning === null) run = 'loading';
  // (Codex VRM live review 46) the last read failed: the stored / running values are older ones - not known (the running run's
  // own report that its VRM real orders started still wins below)
  else if (st.stale && !(botRunning && liveOrders?.vrm === true)) run = 'unknown';
  // (Codex VRM live review 21) stopped, live stored, the next start a dry-run (status.desired.dry_run): no real order will go out
  else if (!botRunning) run = stored === 'live' && (nextDry || sellRefuses || modeRefuses) ? 'live_refused' : stored;
  // (Codex live review 1/2/9) 실전 when the run said its real orders started (live_orders.vrm true) - that wins over the running
  // settings (stale / missing); a running mode that is not reported is not taken for paper
  else if (liveOrders?.vrm === true) run = 'live';
  else if (st.enabled.running === null) run = 'unknown';
  else if (!st.enabled.running) run = 'off';
  else if (st.mode.running === 'live') run = liveOrders?.vrm === false ? 'live_refused' : 'unknown';
  else if (st.mode.running === 'paper') run = 'paper';
  else run = 'unknown';
  const running = botRunning === true;
  const pending = running && run !== 'unknown' && !st.stale && ((run === 'live_refused' ? 'live' : run) !== stored || st.enabled.pending || st.mode.pending);
  const tone: VrmBoard['tone'] = run === 'live' || run === 'live_refused' ? 'live' : run === 'paper' ? 'paper' : 'off';
  const status = botRunning === null ? '확인 중' : running ? (pending ? '실행 중 · 재시작 대기' : '봇 실행 중') : '봇 꺼짐';
  const eyebrow = `VRM 매매 · ${status} · 설정 ${st.stale ? '확인 안 됨' : on ? 'ON' : 'OFF'}`;
  const after = pending ? ` · 재시작 후 ${on && st.mode.invalid ? 'VRM_MODE 값 오류 (신규 매수 없음)' : RUN_KO[stored]}` : '';
  const suffix = running && (run === 'paper' || run === 'live') ? ' 중' : '';
  let sub: string;
  if (run === 'loading') sub = '서버 상태를 불러오는 중입니다';
  else if (run === 'unknown' && st.stale) sub = '설정을 읽지 못함 (마지막으로 읽은 값) · 지금 / 재시작 후 매수 방식 확인 안 됨 - 다시 읽힐 때까지 기다리세요';
  else if (run === 'live' && st.stale) sub = '실제 계좌로 주문합니다 (실행 중인 봇의 실전 시작 보고) · 설정을 읽지 못함 - 재시작 후 동작 확인 안 됨';
  else if (run === 'unknown' && on && st.mode.invalid && !running) sub = "VRM_MODE 값 오류 ('paper' / 'live' 아님) · 재시작해도 신규 매수 없음 - 가상 / 실전을 다시 고르세요";
  else if (run === 'unknown') sub = st.enabled.running === null ? '실행 중인 봇이 이 방식을 알리지 않음 (재시작 전 코드)' : '실행 중인 봇이 실전 주문 상태를 알리지 않음 (주문 여부 확인 전)';
  else if (run === 'off') sub = '신규 매수 안 함 · 오늘 가상 보유분은 청산만';
  // (Codex VRM live review 24) paper = new VRM buys are paper only; real holdings bought before keep the VWAP live book's exits
  else if (run === 'paper') sub = '신규 매수는 가상으로만 기록 (실제 매수 주문 없음) · 가상 청산은 VWAP 가상 설정 · 이미 실전으로 산 보유분은 VWAP 실전 장부 설정대로';
  // (Codex VRM live review 28) stopped after a run whose record failure stopped the live buys (last_run vrm_refused record): r038
  // keeps that day's halt file (vrm_live_halt_<date>.json) - a restart the same day buys nothing real either
  else if (run === 'live' && !running && liveOrders?.vrm_refused === 'record')
    sub = '실전 설정 · 직전 실행이 신호 / 거래 기록 실패로 실전 신규 매수를 멈춤 - 같은 날 다시 시작해도 멈춘 채 (vrm_signals / vrm_paper 기록 확인 필요) · 다음 날부터 다시 실전';
  // (Codex VRM live review 27) stopped with the VWAP sell mode not read: whether the next start turns the real orders on is not known
  else if (run === 'live' && !running && sellMode === null) sub = '실전 설정 · VWAP 자동 매도 설정을 읽지 못해 다음 시작에서 실전 주문이 켜질지 확인 안 됨 (전체여야 켜짐)';
  // (Codex VRM live review 29) a stopped bot promises no real order: r003 checks its conditions at the start (also today's record
  // halt, which a later paper run hides from last_run) - only the running bot's live_orders.vrm true says it orders
  else if (run === 'live' && !running) sub = `실전 설정 · 다음 시작 때 봇이 실전 조건을 확인 (${VRM_LIVE_CONDITIONS_KO}) - 맞으면 실제 계좌로 주문, 아니면 신규 매수 없음`;
  else if (run === 'live') sub = '실제 계좌로 주문합니다 · VWAP 실전 한도 · 청산 공유';
  else if (!running && nextDry && stored === 'live') sub = '실전 설정 · 다음 시작이 dry-run 이라 실제 매수 · 청산 주문 없음 (직접 관리) · 가상 매수도 없음';
  else if (!running && modeRefuses && stored === 'live')
    sub = `실전 설정 · 매매 방식이 '${strategyMode}' 라 다음 시작에서 실전 신규 매수 안 함 (normal 에서만) · 이미 산 VWAP 실전 보유분은 VWAP 매도 설정대로 · 가상 매수도 없음`;
  else if (!running && sellRefuses && stored === 'live')
    // (Codex VRM live review 30) only the new live buys are refused: stop_only still sends the real stop-loss sells
    sub = `실전 설정 · VWAP 자동 매도가 '${sellMode === 'off' ? '끔' : '손절만'}' 이라 다음 시작에서 실전 신규 매수 안 함 (VWAP 자동 매도 '전체' 필요) · `
      + `이미 산 VWAP 실전 보유분은 ${sellMode === 'off' ? '봇이 팔지 않음 (직접 관리)' : '순손실 손절만 실제 매도 주문'} · 가상 매수도 없음`;
  // (Codex VRM live review 15) a record failure can stop live buys during a run that already ordered: not "never enabled"
  else if (liveOrders?.vrm_refused === 'record') sub = '신호 / 거래 기록 실패로 오늘 실전 신규 매수 멈춤 (vrm_signals / vrm_paper 기록) · 그 전에 낸 실전 주문 / 보유가 있을 수 있음 (VWAP 실전 장부가 청산) · 가상 매수도 없음';
  // (Codex VRM live review 31) only the new live buys are off: the VWAP live book's real exits go on by its sell mode (stop_only:
  // real stop-loss sells) - the running bot's mode may differ from the stored one, so told without naming it
  // (Codex VRM live review 32) a dry-run run sends no real exit order either
  // (Codex VRM live review 33) a dry-run run that refused for another reason first (config): still no real order at all - nextDry
  // is the running run's dry_run while it runs (VrmBoardCard)
  else if (liveOrders?.vrm_refused === 'dry_run' || (running && nextDry)) sub = '실전 스위치 켜짐 · dry-run 실행이라 실제 매수 · 청산 주문 모두 없음 (이미 산 실전 보유분은 직접 관리) · 가상 매수도 없음';
  else sub = `실전 스위치 켜짐 · 봇이 실전 신규 매수를 켜지 않음 (${vrmRefusedKo(liveOrders?.vrm_refused)}) · 이미 산 VWAP 실전 보유분은 VWAP 매도 설정대로 (실제 매도 주문이 나갈 수 있음) · 가상 매수도 없음`;
  // bot stopped: the last run refused the real orders its settings may allow again
  const lastRun = botRunning === false && stored === 'live' && liveOrders?.vrm === false && liveOrders.vrm_refused && liveOrders.vrm_refused !== 'off'
    ? (liveOrders.vrm_refused === 'record'
      ? ' · 지난 실행에서 신호 / 거래 기록 실패로 실전 신규 매수가 멈춤 (그 전 실전 주문이 있을 수 있음)'
      : ` · 지난 실행에서 실전 신규 매수가 켜지지 않음 (${vrmRefusedKo(liveOrders.vrm_refused)})`) : '';
  return { tone, run, eyebrow, headline: `${RUN_KO[run]}${suffix}`, sub: `${sub}${lastRun}${after}`, pending, on, mode };
}
/** (Codex VRM live review 46) the note under a VRM card whose stored switch is off: '' = none (on, or stale settings - nothing
 *  claimed); a running bot still buying (its run live / paper) stops only after a restart */
/** [2026-12-21] the timeline's short badge of a VRM banner state: [text, class (tl-mode live / paper / off), tooltip] */
export function vrmBadge(b: VrmBoard | null): [string, 'live' | 'paper' | 'off', string] {
  if (!b) return ['확인 안 됨', 'off', 'VRM 설정을 아직 읽지 못함'];
  const t = `${b.headline} · ${b.sub}`;
  if (b.run === 'live') return ['실제', 'live', t];
  if (b.run === 'paper') return ['가상', 'paper', t];
  if (b.run === 'live_refused') return ['실제 · 매수 없음', 'off', t];
  if (b.run === 'off') return ['꺼짐', 'off', t];
  return [b.run === 'loading' ? '확인 중' : '확인 안 됨', 'off', t];
}

export function vrmOffNote(b: Pick<VrmBoard, 'on' | 'run'>, botRunning: boolean | null, stale: boolean): string {
  // (Codex VRM live review 47) whether a bot runs is not known yet: no claim
  if (b.on || stale || botRunning === null) return '';
  if (botRunning === true && b.run !== 'off')
    return `재시작 후 신규 매수 안 함 - 지금 실행 중인 봇은 ${b.run === 'live' ? '실전 매수를 계속할 수 있음 (실제 주문)' : b.run === 'paper' ? '가상 매수를 계속함' : '매수 여부 확인 안 됨'} · 오늘 가상 보유분은 청산만. 켜면 실전 모드로 다시 시작합니다 (확인 창 2회).`;
  return '신규 매수 안 함 · 오늘 가상 보유분은 청산만. 켜면 실전 모드로 다시 시작합니다 (확인 창 2회).';
}
const VRM_RUN_DETAIL_KO: Partial<Record<VrmRun, string>> = { live: '실제 매매', live_refused: '실제 매매 거부 (신규 매수 없음)', paper: '가상 매매', off: '꺼짐' };
/** (Codex VRM live review 47) the detail card's tag: the stored setting, and while the running bot still does something else
 *  (pending, e.g. stored off while its run buys live) what it does now */
export function vrmDetailTag(st: VrmState, b: Pick<VrmBoard, 'pending' | 'run'>): string {
  // (Codex VRM live review 48) stale settings: the stored value is not known; a confirmed live run (live_orders.vrm) is still said
  if (st.stale) return b.run === 'live' ? '설정 확인 안 됨 · 실행 중 실제 매매' : '설정 확인 안 됨';
  const stored = st.enabled.effective ? (st.mode.invalid ? '설정 오류' : st.mode.effective === 'live' ? '실전' : '가상') : '꺼짐';
  return b.pending ? `${stored} · 실행 중 ${VRM_RUN_DETAIL_KO[b.run] || '확인 안 됨'}` : stored;
}
/** (Codex VRM live review 47) the detail card's restart note (shown whether the stored switch is on or off): '' = none */
export function vrmPendingNote(b: Pick<VrmBoard, 'pending' | 'run' | 'on'>, stale = false): string {
  // (Codex VRM live review 48) stale settings + a run that reported its real orders started: the real buys are said, the restart
  // is not claimed
  if (stale) return b.run === 'live' ? '실행 중: 실제 매매 (실행 중인 봇의 실전 시작 보고) - 실제 매수 주문이 나갈 수 있음 · 설정을 읽지 못해 재시작 후 동작은 확인 안 됨' : '';
  if (!b.pending) return '';
  const now = VRM_RUN_DETAIL_KO[b.run] || '확인 안 됨';
  return b.run === 'live' && !b.on
    ? `→ r003 재시작 후 적용 (실행 중: ${now} - 재시작 전까지 실제 매수 주문이 나갈 수 있음)`
    : `→ r003 재시작 후 적용 (실행 중: ${now})`;
}
/** [2026-12-20] (Codex live review 1) VRM set to live (stored, or the running bot's values): r003 keeps the exits of the VWAP live
 *  book then (side_live_exits_off) - whatever VWAP_LIVE_EXIT_WHEN_OFF says. null = not known */
export function vrmLiveSet(st: VrmState | undefined, running: boolean, liveOrders?: VrmLiveOrders | null): boolean | null {
  // (Codex live review 11) the run's own report that its VRM real orders started wins (as vrmBoard)
  if (running && liveOrders?.vrm === true) return true;
  if (!st) return false;                       // a server without VRM: nothing changes the VWAP exits
  // (Codex VRM live review 45) the last read failed: older values (live or paper) - not known, nothing is promised
  if (st.stale) return null;
  if (running) {
    if (st.enabled.running === null) return null;
    if (!st.enabled.running) return false;
    return st.mode.running === null ? null : st.mode.running === 'live';   // (Codex live review 2) not reported = not known
  }
  return st.enabled.effective && st.mode.effective === 'live';
}
/** (Codex live review 2) leaving VRM live: the VWAP live book's exits stop after the restart when the VWAP live switch is off and
 *  VWAP_LIVE_EXIT_WHEN_OFF is false (r003 side_live_exits_off) - the warning for the confirm, '' when the exits go on / not known */
/** (Codex VRM live review 24/25) what the bot does with real VWAP book holdings under the stored VWAP_AUTO_SELL_MODE - the
 *  sentence's own verb (never "sells" followed by "does not sell"): all = its exit rules, stop_only = the net stop loss only,
 *  off = nothing (r003 side exits); null = not read. keepOn: "계속" (exits that go on after a switch) */
export function vwapExitClause(sellMode: string | null, keepOn = false): string {
  const k = keepOn ? '계속 ' : '';
  if (sellMode === 'all') return `봇이 ${k}실제 주문으로 청산 기준에 따라 매도합니다.`;
  if (sellMode === 'stop_only') return `봇이 ${k}순손실 손절만 실제 주문으로 매도합니다 (VWAP 매도 설정 손절만 - 익절 · 시간 · 당일 청산 없음, 직접 관리).`;
  if (sellMode === 'off') return '봇이 팔지 않습니다 (VWAP 매도 설정 끔 - 손절도 하지 않음, 직접 관리).';
  return 'VWAP 매도 설정대로 처리됩니다 (설정 확인 안 됨 - 전체면 청산 기준, 손절만이면 손절만, 끔이면 팔지 않음).';
}
export function vrmLeaveLiveNote(vwapLiveOn: boolean | null, vwapExitWhenOff: boolean | null, dry = false, sellMode: string | null = 'all'): string {
  // (Codex VRM live review 22) leaving live stops new real buys only; the VWAP live book's holdings are told as they will be
  if (dry) return '\n\n다음 시작이 dry-run 이라 이미 실전으로 산 VWAP 실전 장부 보유분(VRM이 산 것 포함)의 청산 주문도 나가지 않습니다 (봇이 팔지 않음 - 직접 관리).';
  if (vwapLiveOn === true || vwapExitWhenOff === true)
    return '\n\n신규 실전 매수만 멈춥니다. 이미 실전으로 산 VWAP 실전 장부 보유분(VRM이 산 것 포함)은 (' +
      (vwapLiveOn === true ? 'VWAP 실전 켜짐' : 'VWAP_LIVE_EXIT_WHEN_OFF 켜짐') + ') ' + vwapExitClause(sellMode, true);
  if (vwapLiveOn === null || vwapExitWhenOff === null)
    return '\n\n이미 실전으로 산 VWAP 실전 장부 보유분의 청산 여부는 확인 안 됨 (설정을 읽지 못함) - 재시작 전에 확인하세요.';
  return '\n\n주의: VWAP 실전이 꺼져 있고 VWAP_LIVE_EXIT_WHEN_OFF 가 꺼져 있어, 재시작 후 VWAP 실전 장부 보유분(VRM이 산 것 포함)은 ' +
    '봇이 팔지 않습니다 (손절 · 익절 · 당일 청산 모두 안 함 - 직접 관리).';
}
/** (Codex live review 10/11) the VWAP confirms' one sentence on the real VWAP holdings after the change: VRM live keeps their
 *  exits; else VWAP_LIVE_EXIT_WHEN_OFF (realExit of offHoldings, stored values); null = not known (nothing claimed) */
export function vwapRealHoldingsKo(vrmLive: boolean | null, realExit: boolean | null, dry = false, sellMode: string | null = 'all'): string {
  // (Codex VRM live review 12) the next start's dry-run sends no exit order: never promise the automatic exits then
  if (dry && (vrmLive === true || realExit === true))
    return '다음 시작이 dry-run 이라 이미 실전으로 산 VWAP 보유분의 청산 주문도 나가지 않습니다 (봇이 팔지 않음 - 직접 관리하세요).';
  if (vrmLive === true)
    return sellMode === 'all' ? VRM_VWAP_EXIT_NOTE
      : 'VRM 매매가 실전으로 설정돼 있어, 이미 실전으로 산 VWAP 실전 장부 보유분(VRM이 산 것 포함)은 ' + vwapExitClause(sellMode, true);
  if (realExit === true)
    return sellMode === 'all' ? '이미 실전으로 산 VWAP 보유분은 봇이 계속 청산 기준으로 매도합니다 (실전 꺼짐 후에도 청산 설정).'
      : '이미 실전으로 산 VWAP 보유분은 (실전 꺼짐 후에도) ' + vwapExitClause(sellMode, true);
  if (realExit === false && vrmLive === false) return '이미 실전으로 산 VWAP 보유분은 봇이 팔지 않습니다 (직접 관리 - 손절도 하지 않음).';
  return '이미 실전으로 산 VWAP 보유분의 매도 여부는 확인 안 됨 (설정을 읽지 못함) - 재시작 전에 확인하세요.';
}
/** (Codex VRM live review 50) the VWAP live-on confirm's holdings sentences from the stored sell scope (scopeAll: VWAP_AUTO_SELL_SCOPE
 *  all; null = not read) and what happens to the real holdings once VWAP live is off again (vwapRealHoldingsKo: VRM live /
 *  VWAP_LIVE_EXIT_WHEN_OFF / sell mode / dry-run) - never "직접 매수분은 팔지 않음" / "직접 관리" when that is not so */
export function vwapLiveOnHoldingsKo(scopeAll: boolean | null, vrmLive: boolean | null, realExit: boolean | null, dry = false,
  sellMode: string | null = 'all'): string {
  const scope = scopeAll === true
    ? 'VWAP 자동 매도 대상이 전체 보유라, VWAP 매매가 산 종목을 청산할 때 같은 종목의 직접 매수분도 함께 매도됩니다.'
    : scopeAll === null
      ? 'VWAP 자동 매도 대상은 확인 안 됨 - 전체 보유이면 VWAP 매매가 산 종목을 청산할 때 같은 종목의 직접 매수분도 함께 매도됩니다.'
      : 'VWAP 매매가 산 수량은 VWAP 매매 규칙으로만 팔고, 같은 종목의 직접 매수분은 팔지 않습니다.';
  return `${scope} 실전을 끈 뒤(가상 / OFF): ${vwapRealHoldingsKo(vrmLive, realExit, dry, sellMode)}`;
}
/** (Codex VRM live review 50) the VWAP-on (paper) confirm: only the VWAP method's new buys are paper; VRM live (its own real buys
 *  into the VWAP live book) and the real holdings' exits are told apart */
export function vwapPaperOnKo(vrmLive: boolean | null, realExit: boolean | null, dry = false, sellMode: string | null = 'all',
  strategyMode: string | null = null): string {
  // (Codex VRM live review 51) the stored VRM live setting vs. whether the next start can buy real at all (r003 _vrm_live_config_ok:
  // not a dry-run, VWAP_AUTO_SELL_MODE all, TRADING_STRATEGY_MODE normal; null = not read - the condition is named)
  const blocked = dry ? '다음 시작이 dry-run 이라' : sellMode === 'off' || sellMode === 'stop_only' ? `VWAP 매도 설정이 ${sellMode === 'off' ? '끔(off)' : '손절만(stop_only)'}이라`
    : strategyMode !== null && strategyMode !== 'normal' ? `매매 방식이 '${strategyMode}' 라` : '';
  const ifs = [sellMode === null ? 'VWAP 매도 설정이 전체' : '', strategyMode === null ? '매매 방식이 normal' : ''].filter(Boolean).join(' · ');
  const may = `그 방식의 실제 매수 주문은 이와 별개로 나갈 수 있습니다${ifs ? ` (${ifs}이면)` : ''} (VWAP 실전 장부 · 한도 공유, 다음 시작 때 실전 조건 확인).`;
  const vrm = vrmLive === true
    ? (blocked ? ` VRM 매매가 실전으로 설정돼 있지만 ${blocked} 그 방식의 실제 매수 주문은 나가지 않습니다.`
      : ` 주의: VRM 매매가 실전으로 설정돼 있어, ${may}`)
    : vrmLive === null
      ? (blocked ? ` VRM 매매의 실전 여부는 확인 안 됨 - 다만 ${blocked} 그 방식의 실제 매수 주문은 나가지 않습니다.`
        : ` VRM 매매의 실전 여부는 확인 안 됨 - 실전이면 ${may}`)
      : '';
  return 'VWAP 매매를 켭니다 - 가상 매매로 시작합니다 (VWAP 매매의 신규 매수는 실제 주문 없이 가상 매매 탭의 "VWAP 매매" 장부에 기록). ' +
    `VWAP 매매의 실제 매수는 "실제 매매"를 따로 켜야 나갑니다.${vrm}\n${vwapRealHoldingsKo(vrmLive, realExit, dry, sellMode)}`;
}
/** (Codex VRM live review 12) the VWAP-off confirm's paper sentence from the stored METHOD_OFF_HOLDS (paperExit) */
export function vwapPaperHoldingsKo(paperExit: boolean | null): string {
  if (paperExit === true) return '가상 보유분은 청산 기준으로 정리합니다.';
  if (paperExit === false) return '가상 보유분은 팔지 않습니다.';
  return '가상 보유분 처리는 확인 안 됨 (설정을 읽지 못함).';
}
// (Codex live review 10) replaces the "직접 관리" sentence of the VWAP confirms (never next to it)
export const VRM_VWAP_EXIT_NOTE = 'VRM 매매가 실전으로 설정돼 있어, 이미 실전으로 산 VWAP 실전 장부 보유분(VRM이 산 것 포함)은 봇이 계속 청산 기준으로 매도합니다.';
/** the r016 set changes of the board's switches */
export function vrmSwitchChanges(target: 'off' | VrmMode): Record<string, boolean | string> {
  // (Codex live review 2) off also stores paper: a later 'on' (also an older app's VRM_ENABLED alone) never starts real orders
  return target === 'off' ? { [VRM_ENABLED_KEY]: false, [VRM_MODE_KEY]: 'paper' } : { [VRM_ENABLED_KEY]: true, [VRM_MODE_KEY]: target };
}
/** the first live confirm. (Codex VRM live review 19) dry = the next start is a dry-run (status.desired.dry_run): no real buy and
 *  no exit order then - the holdings are not sold by the bot, never promised */
export function vrmLiveWarning1(dry: boolean, vwapScopeAll: boolean | null = false, sellMode: string | null = 'all', strategyMode: string | null = null): string {
  const exits = dry
    ? '주의: 다음 시작이 dry-run 으로 설정돼 있어, 그 실행에서는 실제 매수 주문도 VWAP 실전 장부 보유분의 청산 주문도 나가지 않습니다 (봇이 팔지 않음 - 직접 관리하세요).'
    : '실전으로 설정돼 있는 동안은 VWAP 실전이 꺼져 있어도 VWAP 실전 장부의 보유분(기존 VWAP 보유분 포함)은 ' + vwapExitClause(sellMode);
  // (Codex VRM live review 22/23) VWAP_AUTO_SELL_SCOPE all: the exit sells the whole account quantity of such a symbol - told also
  // for a dry-run start (the stored live setting applies to the later real runs)
  const when = dry ? 'dry-run 이 아닌 실행에서는 ' : '';
  // (Codex VRM live review 25) VWAP sell mode off sells nothing: no scope sentence then
  const scope = sellMode === 'off' ? '' : vwapScopeAll === true ? ` 주의: VWAP 자동 매도 대상이 전체 보유라, ${when}그 종목은 직접 매수한 수량까지 함께 매도됩니다.`
    : vwapScopeAll === null ? ` VWAP 자동 매도 대상은 확인 안 됨 - 전체 보유이면 ${when}직접 매수한 수량까지 매도됩니다.` : '';
  // (Codex VRM live review 20) a dry-run start never promises real buys, also not in the first sentence
  // (Codex VRM live review 25) r003 buys VRM live only with VWAP_AUTO_SELL_MODE all (_vrm_live_config_ok): never promised otherwise
  // (Codex VRM live review 30) r003 buys VRM live only in TRADING_STRATEGY_MODE normal; the other start conditions are told, not promised
  const head = strategyMode !== null && strategyMode !== 'normal'
    ? `VRM 매매를 실전으로 설정합니다 - 하지만 매매 방식이 '${strategyMode}' 라 이 설정에서는 실전 신규 매수가 나가지 않습니다 (normal 에서만 매수).\n\n`
    : sellMode === 'stop_only' || sellMode === 'off'
    ? `VRM 매매를 실전으로 설정합니다 - 하지만 VWAP 매도 설정이 ${sellMode === 'off' ? '끔(off)' : '손절만(stop_only)'}이라 이 설정에서는 실전 신규 매수가 나가지 않습니다 (매도 설정이 전체일 때만 매수).\n\n`
    : sellMode === null
      ? 'VRM 매매를 실전으로 설정합니다 - VWAP 매도 설정이 전체이면' + (dry ? ' dry-run 이 아닌 실행부터' : '') + ' 실제 계좌로 매수 주문이 나갑니다 (매도 설정 확인 안 됨).\n\n'
      : dry
        ? 'VRM 매매를 실전으로 설정합니다 - dry-run 이 아닌 실행부터 실제 계좌로 매수 주문이 나갑니다.\n\n'
        : `VRM 매매를 실전으로 바꿉니다 - 다음 시작 때 실전 조건(${VRM_LIVE_CONDITIONS_KO})이 맞으면 실제 계좌로 매수 주문이 나갑니다.\n\n`;
  return head +
    '주문 금액 · 동시 보유 · 하루 매수 · 하루 손실 한도와 청산은 VWAP 매매의 실전 설정을 그대로 쓰고, VWAP 실전과 한도를 나눠 씁니다. ' +
    '산 종목은 VWAP 실전 장부에 기록됩니다 (사유 VRM).\n\n' + exits + scope + '\n\n' +
    '실전 중에는 이 방식의 가상 매수가 없습니다. r003 재시작 후 적용됩니다.';
}
export const VRM_LIVE_WARNING_2 =
  '마지막 확인: 7~12월 117일 백테스트는 거래당 평균 -0.62%, 승률 19%, 모든 날 손실이었습니다 (2026-12-20).\n\n그래도 실전으로 바꿀까요?';
