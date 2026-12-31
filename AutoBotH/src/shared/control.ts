/*
 * Update log
 * - [2026-12-25] type=fix - (user: "3.5 (350.00%)") PERCENT_UNIT_PCT + the rule / Edge AI adaptive exit steps, Edge AI extra / paper /
 *   crash-open exits, the tick cost caps, MARKET_REGIME_RS_BYPASS_PCT and SWING_*_PCT (already in percent; pctHint display only)
 * - [2026-12-18] type=feat - SchemaKey.doc (the r001 source comment of the key), SchemaDoc.engine (`schema --all`: the adaptive exit
 *   engine fields with their description, per method the r001 dict key, stored overrides and effective values) (user 2026-12-18)
 * - [2026-12-13] type=fix - (Codex 19th re-review) stopOutcome: stopped only with proof (running false, the service readable and
 *   inactive / failed, nothing outside it, no auto-restart); a status without that proof is not known; auto-restart counts as up;
 *   knownStopped = that proof
 * - [2026-12-13] type=feat - (Codex 18th re-review) stopOutcome(after) / knownStopped(s): what a stop left (stopped / still running -
 *   the unit or an r003 outside it / not known); emergencyLockChanges + runEmergencyStop: the 비상 정지 flow (lock every live switch
 *   on or not read, then always the stop; result per part); watchlistRestartNote: what happened to r003 after a watch-list save
 *   ([2026-12-13] Codex 20th re-review: + 'unconfirmed' = the restart sent, the status after it not read; Codex 28th: 'unknown' shows
 *   its reason when there is one)
 * - [2026-12-13] type=fix - (Codex 21st re-review) startOutcome(after): running / stopped / unknown after a start or restart
 * - [2026-12-13] type=feat - (Codex 17th re-review) emergencyLockText(res): the 비상 정지 lock result per key - locked (accepted) /
 *   refused (rejected with the reason) / failed - instead of one ok / failed for the whole write
 * - [2026-12-13] type=fix - (Codex 16th re-review) serviceButtons: stop / restart without a service state only for a running bot of an
 *   available service with no r003 outside it (a systemd stop would leave that one running; restart is refused by the server)
 * - [2026-12-13] type=fix - (Codex 15th re-review) serviceButtons(s, busy, running): start / stop / restart from the caller's
 *   botRunningOf reading (a running bot without its running field: no start; without a service state: stop / restart allowed);
 *   exitAfterStart(before, after, running) the same; peerDecision asks when the other host's status has no running field
 * - [2026-12-13] type=fix - (Codex 14th re-review) botSummary(s, running): without a service state the caller's botRunningOf reading
 * - [2026-12-09] type=feat - (user 2026-12-09: 설정 창과 제어 창의 중복 정리) managedKeyNote(): the keys the control tab (and 설정 > 운용
 *   시간) store with their own confirmations / r003-running locks are read-only in 설정 > 고급: 전체 설정값, with where to change them
 * - [2026-12-09] type=feat - 매매 시간 = 프리 | 정규장 | 애프터 each (user 2026-12-09): NxtState.pre / .regular = r001 *_NXT_PRE_TRADING /
 *   *_REGULAR_TRADING (NXT_PRE_KEYS / REGULAR_KEYS, undefined on an older server), *_NXT_TRADING = 애프터 now. methodSessionsOf /
 *   methodSessionsRunning (each switch as the method uses it), sessionChanges (the keys one stored choice writes)
 * - [2026-12-07] type=feat - raw data archive (user 2026-12-07): JOB_NAMES + 'archive' / 'unarchive', JobDateRow.archived,
 *   JobDataInfo.archived, JobMissingInfo.archived (r021 / g063)
 * - [2026-12-06] type=feat - ControlState.paperExit removed (server EDGE_ONLY_TP_PCT / SL_PCT / HORIZON_MIN deleted, user 2026-12-06)
 * - [2026-12-06] type=feat - backfill Edge AI codes only: JobStartOpts.edgeOnly, JobMissingInfo.edge_only, JobRun.args.edge_only
 * - [2026-12-05] type=feat - Data job backfill (미수집일 수집, user 2026-12-05): JOB_NAMES + 'backfill', JobStartOpts.since,
 *   days, JobMissingInfo (r016 `job missing`), JobStep.date, JobRun.args since / days / dates
 * - [2026-12-04] type=feat - 매매 시간 per method (user 2026-12-04): NxtState.methods = r001 RULE_ / EDGE_ / VWAP_NXT_TRADING (NXT_METHOD_KEYS,
 *   undefined on a server without the keys), methodNxtOn() - whether the method trades the NXT sessions (with ENABLE_NXT_SESSION /
 *   ENABLE_NXT_TRADING over all three)
 * - [2026-11-30] type=feat - WatchlistDoc.selection (r016 `watchlist get`, user 2026-11-30): the scan's Select / VWAP / EdgeAI lists
 * - [2026-11-23] type=feat - 자동매매 시간 (user 2026-11-23): NxtState.trade = r001 ENABLE_NXT_TRADING as r016 `get` reports it
 *   (undefined on a server without the key), parseNxt reads both keys, nxtTradingOn(); POSTCLOSE_NXT_DEFAULT 20:10 -> 20:05
 * - [2026-11-23] type=fix - quoteCacheMs: 20 s in the NXT-only hours (08:00 - 09:00, 15:30 - 20:00) - was 5 min like the closed market,
 *   so the KIS price of an NXT symbol stood still before the KRX open (r016 quote now asks the KRX+NXT combined price there)
 * - [2026-11-20] type=feat - 운용 시간 (user 2026-11-20): nxtSessionOn() reads r001 ENABLE_NXT_SESSION (off = regular session only);
 *   collectorWindow() and postcloseAt() follow it (regular only: collector check 08:45 - 15:35, post-close job at
 *   settings.postcloseTimeRegular 15:40; NXT: 07:55 - 19:55, settings.postcloseTime 20:10)
 * - [2026-11-17] type=feat - JobDatesInfo (r016 `job dates`: date folders with collected / scannable / picks)
 * - [2026-11-16] type=feat - 수집기 tab: CollectorDetail (r016 collector detail), CollectorPrune, TickExtra, validTickCode
 * - [2026-11-16] type=fix - pctHint: r001 *_PCT keys in percent units (GC_VOLATILITY_MIN_ATR_1MIN_PCT 0.5 = 0.5 %, HYBRID_1MIN_TRIGGER_*, TRIPLE_*,
 *   ANTI_CHASE_*, V2_* ...) are shown as they are - they were multiplied by 100 ("0.5 = 50.00%"); ratio keys unchanged
 * - [2026-11-10] type=feat - Local mode: R016Status.host (platform / backend / host role) + collector, role / job / doctor
 *   response types, JOB_NAMES, scheduler helpers (postcloseDue, collectorWindow, localYmd) and peerDecision() - the cross-host
 *   guard before an r003 start (other host running -> refuse, primary -> switch it to standby, unknown -> ask)
 * - [2026-11-07] type=feat - NXT session: ControlState.nxt (r016 `get ENABLE_NXT_SESSION` - effective / running / pending),
 *   parseNxt() and resolveSessionOpen(): the app's funnel start time follows the server's NXT setting when sessionOpenAuto is on
 *   (NXT on -> 08:00 morning NXT session, off -> 09:00 regular session)
 * - [2026-11-09] type=refactor - Server code folder renamed real_trading_bot/autobot -> real_trading_bot/AutoBot (SERVER_CODE_SUBDIR);
 *   app builds before 2.2.1_003 point at the old folder and fail until rebuilt
 * - [2026-11-07] type=fix - Server code moved to the monorepo folder `<remote root>/real_trading_bot/autobot` (was
 *   `<remote root>/auto_trading_src`). The sub-folder is one constant (SERVER_CODE_SUBDIR) used by the r016 and r015 commands.
 *   r016 `status` gets its own poll interval (statusPollMs): each call starts a Python process on the Raspberry Pi, so it is
 *   not tied to the 10 s log poll - default 30 s, minimum 15 s, 120 s while the window is minimized/hidden.
 *   kstNowIso / quoteCacheMs / CHART_CACHE_MS: main-process reuse windows for r016 quote / bars answers (chart tab load rule)
 * - [2026-11-05] type=feat - r003 remote control (guide 20261105): response types of live_trading/r016_control.py, the command
 *   builder (cd + R016_BY + python + quoted args), the stdout JSON extractor/parser (rc 0 / 2 rejected / 3 systemctl), the
 *   service button rules, the market-hours check on the server's KST timestamp, value-editor parsing per r001 type, the changed-
 *   keys collector for `set`, the history formatter and the watchlist row checks. Pure functions only (unit-tested in
 *   tests/control.test.ts); the app never re-implements the server's validation - it only blocks input it cannot send safely
 * - [2026-11-11] type=feat - JobDataInfo (r016 `job data --date D`: collected data / g002 picks of a date + r004 comparison) and
 *   PicksApplyResult (`watchlist apply --date D`) for the scan-only flow of the data jobs tab
 * - [2026-11-11] type=refactor - JobStartOpts.collect / scan / apply (pipeline steps, r021 --no-*) replace keepWatchlist; JobRun.args
 *   carries the same three flags; PicksApplyResult dropped (the apply step runs inside the r021 job now)
 */

import { shellPath, shellQuote } from './shell';
import type { EdgeLiveLimits, PaperExitState, PaperModeState } from './paper';
import {
  AUTO_SELL_KEY,
  AUTO_SELL_SCOPE_KEY,
  DAY_CLOSE_KEY,
  EDGE_LIVE_KEY,
  EDGE_LIVE_LIMIT_KEYS,
  PAPER_KEY,
  PAPER_LOG_ONLY_KEY,
  RULE_BUY_KEY,
  RULE_PAPER_MODE_KEY,
  RULE_EXIT_KEYS,
  RULE_VARIANT_KEY,
  STRATEGY_KEY,
  VWAP_EXIT_KEYS,
  VWAP_LIVE_KEY,
  VWAP_LIVE_LIMIT_KEYS,
  VWAP_MODE_KEY,
} from './paper';

// ---- response types --------------------------------------------------------------------------

export interface ServiceState {
  available: boolean;
  unit?: string;
  loaded?: boolean;
  /** active | inactive | failed | activating | deactivating */
  active_state?: string;
  /** e.g. running / dead / auto-restart */
  sub_state?: string;
  main_pid?: number | null;
  started_at?: string | null;
  restarts?: number;
  result?: string;
  /** process backend (Windows r020 supervisor) */
  backend?: string;
  supervisor_pid?: number | null;
}

export interface ExternalProc {
  pid: number;
  cmdline: string;
  ppid?: number | null;
}

export interface PendingFile {
  path: string;
  mtime: string | null;
  changed_since_start: boolean;
}

/** r016 status.host / role get (2026-11-10) */
export interface HostRole {
  role: 'primary' | 'standby';
  /** false = no host_role.json (treated as primary) */
  set: boolean;
  by?: string | null;
  at?: string | null;
  note?: string | null;
}

export interface HostInfo {
  platform: string;
  hostname: string;
  machine?: string;
  /** systemd (Linux) | process (r020 supervisor, Windows) */
  backend: string;
  role: HostRole;
  runtime_root: string;
}

export type RoleInfo = HostRole & { ok: boolean; host?: HostInfo; error?: string };

export interface R016Status {
  rule_trailing?: { updated_at: string; mode: string; rows: Record<string, {
    code: string; name: string; book: string; phase: 'HOLDING' | 'ARMED' | 'EXIT_TRIGGERED';
    peak: number | null; line: number | null; observed_at: string;
  }> } | null;

  generated_at: string;
  service: ServiceState;
  running: boolean;
  external_r003: ExternalProc[];
  /** older servers: missing */
  host?: HostInfo;
  collector?: {
    running: boolean;
    pid: number | null;
    started_at: string | null;
    symbols: number;
    last_write: string | null;
    /** codes g011 was started with (null = unknown) */
    subscribed?: string[] | null;
    /** watch codes g011 does not collect (started before the watchlist changed) - [2026-12-05] only the first 40 watch codes */
    missing?: string[];
    /** [2026-12-05] watch codes after the 40th - g011 never subscribes them (KIS websocket limit); older servers: absent */
    over_cap?: string[];
  };
  env: Record<string, string>;
  /** [2026-12-01] r003's own running snapshot (written after its login / market-day check - later than the service start) */
  snapshot?: {
    pid?: number | null;
    started_at?: string | null;
    /** [2026-12-13] the real-order side strategies this run really started (settings + dry-run + fills ledger); {} before they are
     *  set up, absent on an older r003 */
    live_orders?: LiveOrders | null;
  } | null;
  /** [2026-12-13] the last r003 run's real-order state (r003_last_run.json, written with its snapshot; kept after it ends) - the
   *  app reads it while the bot is stopped. null / absent: none, or an older server */
  last_run?: { pid?: number | null; started_at?: string | null; dry_run?: boolean; live_orders?: LiveOrders | null } | null;
  /** [2026-12-01] the running r003's settings are known (its snapshot is there) */
  applied_state_known?: boolean;
  dry_run: boolean;
  /** what the next r003 start uses (r003.env): its dry_run decides whether a running dry-run refusal stays after a restart */
  desired?: { dry_run?: boolean; risk_profile?: string } | null;
  risk_profile: string;
  override_count: number;
  override_errors: string[];
  pending: { overrides?: PendingFile; env?: PendingFile; watchlist?: PendingFile };
  pending_restart: boolean;
  latest_main_log?: string | null;
  watchlist_codes?: number;
  /** [2026-11-28] why the last r003 start ended before the trading loop (null / missing: none, or an older server) */
  last_exit?: LastExit | null;
}

/** [2026-12-13] r003_running.json "live_orders": the real side orders a run really started. vwap_refused: "" = on, "off" = the
 *  switches (VWAP live / VWAP trade / normal mode) were off, "config" = AUTO_SELL_MODE / limits / exit values, "dry_run",
 *  "fills_ledger" (none / broken) */
export interface LiveOrders {
  edge?: boolean;
  vwap?: boolean;
  vwap_refused?: '' | 'off' | 'config' | 'dry_run' | 'fills_ledger';
  /** [2026-12-20] VWAP 회복 모멘텀 live orders (VWAP live book), the same refusal words */
  vrm?: boolean;
  vrm_refused?: '' | 'off' | 'config' | 'dry_run' | 'fills_ledger' | 'runner' | 'record';
}

export interface LastExit {
  /** host time, ISO seconds */
  at: string;
  /** market_closed | standby | already_running | auth_failed | no_watchlist */
  reason: string;
  detail: string;
  code?: number | null;
  pid?: number | null;
}

/** [2026-12-01] (user 2026-12-01: 수집기 탭) the tick collector's reasons in Korean - r016 collector_window ("weekend", "closed day
 *  (r014 calendar)", "outside the collection window (09:00 -15 min ~ 15:30, NXT 08:00 -5 min ~ 20:00)") and the refusals of
 *  collector start / restart / stop. Anything else is returned as it was */
export function collectorReasonKo(s: string | null | undefined): string {
  if (!s) return '';
  let t = String(s).trim().replace(/^not started:\s*/, '').replace(/\s*\(--force to start anyway\)\s*$/, '');
  const win = /^outside the collection window \((.*)\)$/.exec(t);
  if (win) return `수집 시간 밖 (${win[1].replace(/ -(\d+) min/g, ' $1분 전')})`;
  if (t === 'weekend') return '주말';
  if (/^closed day/.test(t)) return '휴장일';
  if (/^host role is standby/.test(t)) return '이 호스트는 standby - 틱 수집은 다른 호스트가 합니다 (KIS 웹소켓은 앱키당 1개)';
  if (/^g011( tick collector)? is not running$/.test(t)) return '틱 수집기가 실행 중이 아닙니다';
  if (/^g011 did not exit in time/.test(t)) return '틱 수집기가 제때 끝나지 않았습니다 - 5분 안에 g022 cron / r003 감시 / 앱이 다시 띄웁니다';
  t = t.replace(/^r003 is running: its supervisor restarts g011 within ~1 min.*$/, 'r003 이 실행 중이라 1분 안에 다시 시작됩니다');
  return t;
}

/** [2026-11-28] one Korean sentence for status.last_exit (the user pressed [실행] and r003 ended at once) */
export function lastExitText(e: LastExit): string {
  const d = (e.detail || '').trim();
  switch (e.reason) {
    case 'market_closed': {
      const day = /^\d{4}-\d{2}-\d{2}/.exec(d)?.[0];
      // [2026-12-01] (user 2026-12-01) a failed holiday check is not a holiday: say what failed (KIS API timeout ...)
      if (/source=fail_closed/.test(d))
        return `${day ? `${day} ` : ''}개장일 확인에 실패해(KIS 휴장일 조회 응답 없음${/calendar_failed/.test(d) ? ', 휴장일 달력도 읽지 못함' : ''}) r003이 안전하게 종료했습니다. 다시 실행하세요.`;
      const why = /reason=weekend/.test(d) ? '주말' : /holiday/i.test(d) ? '공휴일' : '';
      return `${day ? `${day}은(는) ` : '오늘은 '}휴장일${why ? `(${why})` : ''}이라 r003이 시작 직후 스스로 종료했습니다. 개장일에 다시 실행하세요.`;
    }
    case 'standby':
      return '이 호스트의 역할이 standby 라서 r003이 시작을 거부했습니다.';
    case 'already_running':
      return `다른 r003이 이미 실행 중이라 시작을 거부했습니다${d ? ` (${d})` : ''}.`;
    case 'auth_failed':
      return `KIS 인증에 실패해 r003이 종료했습니다${d ? `: ${d}` : ''}.`;
    case 'no_watchlist':
      return '감시목록에 종목이 없어 r003이 종료했습니다. 감시목록을 채운 뒤 다시 실행하세요.';
    default:
      return `r003이 매매를 시작하기 전에 종료했습니다 (${e.reason}${d ? `: ${d}` : ''}).`;
  }
}

/** [2026-11-28] the last_exit of `after` when it was written after `before` was read and r003 is not running (else null) */
export function exitAfterStart(before: R016Status | null | undefined, after: R016Status | null | undefined, running?: boolean | null): LastExit | null {
  const e = after?.last_exit;
  // [2026-12-13] (Codex 15th re-review) running: the caller's botRunningOf reading of `after`; without it status.running as before
  const run = running === undefined ? !!after?.running : running === true; // bot-running-read: no reading given - as before
  if (!e || !after || run) return null;
  if (before?.generated_at && e.at < before.generated_at.slice(0, 19)) return null;
  return e;
}

export type ValueType = 'bool' | 'int' | 'float' | 'str' | 'list' | 'dict' | 'null';

export interface SchemaKey {
  key: string;
  type: ValueType;
  base: unknown;
  override: unknown;
  has_override: boolean;
  effective?: unknown;
  pending: boolean;
  /** conditions.values_meta only - absent in `schema` (every schema key is editable) */
  editable?: boolean;
  /** [2026-12-18] what the key is (r001 source comment); absent on an older server */
  doc?: string;
}

/** [2026-12-18] one adaptive exit engine field (r024 EXIT_FIELD_DOCS) */
export interface EngineField {
  field: string;
  group: string;
  doc: string;
  default: unknown;
  type: 'bool' | 'int' | 'float' | 'str';
  choices?: string[];
}

/** [2026-12-18] one method of the engine: its r001 dict key, the stored field overrides, the effective values; r001_fields = the
 *  fields an r001 scalar key decides (not settable in the dict) */
export interface EngineStrategy {
  key: string;
  overrides: Record<string, unknown>;
  r001_fields: Record<string, string>;
  effective?: Record<string, unknown>;
  error?: string;
}

export interface EngineSchema {
  fields?: EngineField[];
  strategies?: Partial<Record<'rule' | 'edge' | 'vwap', EngineStrategy>>;
  error?: string;
}

export interface SchemaDoc {
  generated_at: string;
  overrides_file?: string;
  errors?: string[];
  keys: SchemaKey[];
  /** [2026-12-18] `schema --all` only, absent on an older server */
  engine?: EngineSchema | null;
}

export interface SetResult {
  ok: boolean;
  accepted: Record<string, unknown>;
  rejected: Record<string, string>;
  restart_required?: boolean;
  paper_closed?: number;
  error?: string;
}

export interface HistoryRow {
  ts: string;
  by: string;
  action: string;
  changes: Record<string, unknown>;
}

export interface WatchEntry {
  code: string;
  name: string;
}

/** [2026-12-25] (dual-basis-swing step 7) r016 selection.swing_open (r042 status_doc) - paper only, no orders */
export interface SwingOpenDoc {
  date: string | null;
  status: string | null;
  picks: { code: string; name?: string; price?: number; order?: number }[];
  book: { code: string; name?: string; entry_day?: string; entry_price?: number; last_price?: number; last_day?: string;
    days_held?: number; max_pct?: number; min_pct?: number; pct?: number | null; flags?: string[]; pick_order?: number }[];
  closed_recent: Record<string, unknown>[];
  summary: { n: number; wins?: number; avg_pct?: number | null; avg_net_pct?: number | null };
  book_error?: string;
}

export interface WatchlistDoc {
  path: string;
  mtime: string | null;
  header: string[];
  codes: WatchEntry[];
  /** [2026-11-30] r016 `watchlist get`: the selection lists of the scan r004 came from (null list = its file is missing; absent =
   *  an older server) - AutoBotHtsH's watchlist tabs: the date tab and "Select" = the g002 picks, "EdgeAI" / "VWAP" = g060's lists.
   *  [2026-12-21] vrm: the VWAP 회복 모멘텀 target list (the fixed VRM tab; [] = every watched symbol; missing on an older server)
   *  [2026-12-21] targets: the stored target list of each method (the watchlist tabs show these when present); vrm_follow_vwap:
   *  the VRM list follows the VWAP list */
  selection?: {
    scan_date: string | null;
    select: WatchEntry[] | null;
    vwap: WatchEntry[] | null;
    edge: WatchEntry[] | null;
    vrm?: WatchEntry[];
    vrm_follow_vwap?: boolean;
    targets?: Partial<Record<'select' | 'edge' | 'vwap', WatchEntry[]>>;
    /** [2026-12-25] (dual-basis-swing step 7) r042 status_doc: the latest 09:30 swing picks (paper buys) up to today, the paper
     *  swing book (newest entry first), the last 20 closed positions and their totals; missing = older server / not readable */
    swing_open?: SwingOpenDoc;
    mtime: string | null;
  } | null;
}

export interface WatchlistSetResult {
  ok: boolean;
  count?: number;
  backup?: string | null;
  path?: string;
  error?: string;
}

export interface ServiceResult {
  ok: boolean;
  verb?: string;
  stderr?: string;
  error?: string;
  service?: ServiceState;
  external_r003?: ExternalProc[];
}

/** One parsed r016 call. `ok` = exit 0 and the JSON does not say otherwise. */
export interface R016Result<T = unknown> {
  ok: boolean;
  rc: number | null;
  data: T | null;
  /** human readable reason when !ok (server message verbatim when there is one) */
  error?: string;
  stderr: string;
}

/** Renderer-facing control state pushed by the main process ('control' channel). */
export interface ControlState {
  status: R016Status | null;
  /** epoch ms of the last successful status */
  statusAt?: number;
  /** running service verb ('start' | 'stop' | 'restart') or another long action, null = idle */
  busy: string | null;
  /** last status error (SSH down, r016 missing, ...) */
  error?: string;
  /** result line of the last service action */
  lastAction?: { verb: string; ok: boolean; message: string; at: number };
  /** server ENABLE_NXT_SESSION (r016 get) - undefined until read */
  nxt?: NxtState;
  /** [2026-11-12] server EDGE_ONLY_MODE (Edge-AI-only paper trading, r022) - undefined until read / on a server without it */
  paper?: PaperModeState;
  /** [2026-11-12] server TRADING_STRATEGY_MODE (normal / basic / edge) - undefined until read */
  strategy?: PaperModeState;
  /** [2026-11-12] server AUTO_SELL_MODE (all / stop_only / off) - undefined until read / on a server without it */
  autoSell?: PaperModeState;
  /** [2026-11-13] server AUTO_SELL_SCOPE (bot_only / all) - undefined until read / on a server without it */
  autoSellScope?: PaperModeState;
  /** [2026-11-23] server EDGE_ONLY_LOG_ONLY ('true' = candidates only, no paper buys) - undefined until read / on a server without it */
  paperLogOnly?: PaperModeState;
  /** [2026-11-25] server RULE_BUY_ENABLED ('true' = rule-based new buys on) - undefined until read / older server */
  ruleBuy?: PaperModeState;
  /** [2026-12-11] server RULE_PAPER_MODE ('off' / 'paper') - undefined until read / older server */
  rulePaperMode?: PaperModeState;
  /** [2026-11-27] server VWAP_TRADE_MODE ('off' / 'paper') and its exits - undefined until read / older server */
  vwapMode?: PaperModeState;
  vwapExit?: PaperExitState;
  /** [2026-11-27] server VWAP_TRADE_LIVE_ORDERS and its limits VWAP_LIVE_* - undefined until read / older server */
  vwapLive?: PaperModeState;
  /** [2026-12-19] VWAP_REBOUND_ENTRY (VWAP 매수 방식: 'false' 추세 / 'true' 저점 반등) */
  vwapRebound?: PaperModeState;
  /** [2026-12-20] VWAP 회복 모멘텀 (r038, paper only): VRM_* - undefined until read / older server */
  vrm?: import('./vrm').VrmState;
  /** [2026-12-25] (dual-basis step 2) per-method bar bases r001 <M>_BASIS_1M / _60T - undefined until read / older server */
  barBasis?: import('./barBasis').BarBasisState;
  /** [2026-12-30] RULE_ / EDGE_ / VWAP_STOP_LOSS_ON - undefined until read / older server */
  stopLoss?: import('./stopLoss').StopLossState;
  /** [2026-12-31] the Edge AI plan (server r001 EDGE_PAPER_SPLIT_EXIT) - undefined until read / older server */
  edgePlan?: import('./edgePlan').EdgePlanState;
  vwapLiveLimits?: EdgeLiveLimits;
  /** [2026-12-02] server EDGE_ / VWAP_LIVE_EXIT_WHEN_OFF (shares of a side strategy once its real orders are off: exits go on /
   *  left to the user) - a method the server does not know is left out */
  exitWhenOff?: import('./paper').ExitWhenOff;
  /** [2026-12-03] server DAY_CLOSE_ENABLED (당일 청산) - undefined until read / older server */
  dayClose?: PaperModeState;
  /** [2026-12-13] server METHOD_OFF_HOLDS (an off method keeps its rule real / paper holdings) - undefined until read / older server */
  offHolds?: PaperModeState;
  /** [2026-11-27] server RULE_TRADE_VARIANT ('normal' / 'extended') - undefined until read / older server */
  ruleVariant?: PaperModeState;
  /** [2026-11-25] server RULE_EXIT_TP_PCT / SL_PCT / HORIZON_MIN (the rule strategy's own exit bounds, 0 = not applied) - older server: undefined */
  ruleExit?: PaperExitState;
  /** [2026-11-25] server EDGE_LIVE_ORDERS ('true' = Edge AI live orders beside the rule strategy) - undefined until read / older server */
  edgeLive?: PaperModeState;
  /** [2026-11-25] server EDGE_LIVE_ORDER_KRW / MAX_POSITIONS / MAX_ENTRIES_PER_DAY / DAILY_LOSS_KRW - undefined until read / older server */
  edgeLiveLimits?: EdgeLiveLimits;
  /** [2026-11-27] server RULE_ / EDGE_ / VWAP_TARGET_CODES (per-method target symbols; a method an older server does not know is absent) */
  targets?: import('./methodUnits').MethodTargets;
  /** [2026-12-16] Adaptive Exit Engine 8-parameter configs per strategy (rule / edge / vwap) */
  adaptiveExit?: Partial<Record<import('./paper').ControlStrategy, import('./paper').AdaptiveExitState>>;
  /** [2026-12-16] Edge AI extra TP / SL / Horizon bounds (EDGE_EXIT_TP_PCT / SL_PCT / HORIZON_MIN, 0 = none) */
  edgeExit?: PaperExitState;
  /** [2026-12-16] Live & paper order limit pairs per strategy (rule / edge / vwap) */
  strategyLimits?: Partial<Record<import('./paper').ControlStrategy, import('./paper').StrategyLimitsPair>>;
  /** [2026-12-16] Independent per-strategy sell settings (mode / scope / dayClose) */
  strategySell?: Partial<Record<import('./paper').ControlStrategy, import('./paper').StrategySellState>>;
}

/** [2026-11-13] one account holding as r016 `holdings` reports it (r023 snapshot): the bot's and the hand-bought quantity */
export interface HoldingRow {
  code: string;
  name: string;
  qty: number;
  bot_qty: number;
  manual_qty: number;
  avg_price: number;
  current_price: number;
  buy_time: string | null;
  bought_today: boolean;
}

/** r016 `holdings`: available=false until r003 (with r023) has synced the account once */
export interface HoldingsDoc {
  ok: boolean;
  available: boolean;
  running: boolean;
  age_seconds?: number | null;
  updated_at?: string;
  date?: string;
  auto_sell_scope?: string;
  holdings: HoldingRow[];
}

/** r001 ENABLE_NXT_SESSION as r016 `get` reports it */
export interface NxtState {
  /** value r003 uses at its next start (base or override) */
  effective: boolean;
  /** value the running r003 uses (null = not running / unknown) */
  running: boolean | null;
  base: boolean;
  has_override: boolean;
  /** effective differs from running -> r003 restart needed */
  pending: boolean;
  /** [2026-11-23] r001 ENABLE_NXT_TRADING (orders in the NXT sessions too) - undefined: the server does not know the key yet */
  trade?: NxtFlag;
  /** [2026-12-04] r001 RULE_ / EDGE_ / VWAP_NXT_TRADING (each method's 매매 시간) - undefined: the server does not know the keys yet */
  methods?: Record<NxtMethod, NxtFlag>;
  /** [2026-12-09] r001 RULE_ / EDGE_ / VWAP_NXT_PRE_TRADING (프리) - undefined: an older server (프리 = the method's NXT switch then) */
  pre?: Record<NxtMethod, NxtFlag>;
  /** [2026-12-09] r001 RULE_ / EDGE_ / VWAP_REGULAR_TRADING (정규장 new buys) - undefined: an older server (always on) */
  regular?: Record<NxtMethod, NxtFlag>;
}
export type NxtMethod = 'rule' | 'edge' | 'vwap';
/** [2026-12-09] (user 2026-12-09) the three trading sessions of a method, each on / off */
export interface MethodSessions {
  pre: boolean;
  regular: boolean;
  after: boolean;
}
export const SESSION_KEYS = ['pre', 'regular', 'after'] as const;
export type TradeSession = (typeof SESSION_KEYS)[number];
export const SESSION_KO: Record<TradeSession, string> = { pre: '프리', regular: '정규장', after: '애프터' };
export const SESSION_HOURS: Record<TradeSession, string> = { pre: '08:00~08:50', regular: '09:00~15:20', after: '15:30~19:59' };
/** [2026-12-09] (user 2026-12-09) the first values: 정규장 + 애프터 (r001) */
export const SESSIONS_DEFAULT: MethodSessions = { pre: false, regular: true, after: true };
export interface NxtFlag {
  effective: boolean;
  running: boolean | null;
  base: boolean;
  has_override: boolean;
  pending: boolean;
}

export const NXT_KEY = 'ENABLE_NXT_SESSION';
/** [2026-11-23] 자동매매 시간: real orders in the NXT sessions (only together with NXT_KEY) */
export const NXT_TRADE_KEY = 'ENABLE_NXT_TRADING';
/** [2026-12-04] 매매 시간 per method: true = 프리 / 애프터 + 정규장, false = 정규장만 (needs NXT_KEY and NXT_TRADE_KEY on) */
export const NXT_METHOD_KEYS: Record<NxtMethod, string> = { rule: 'RULE_NXT_TRADING', edge: 'EDGE_NXT_TRADING', vwap: 'VWAP_NXT_TRADING' };
/** [2026-12-09] 프리 (NXT pre-market) per method; NXT_METHOD_KEYS are the 애프터 (after-market) since then */
export const NXT_PRE_KEYS: Record<NxtMethod, string> = { rule: 'RULE_NXT_PRE_TRADING', edge: 'EDGE_NXT_PRE_TRADING', vwap: 'VWAP_NXT_PRE_TRADING' };
/** [2026-12-09] 정규장 new buys per method (off = no new regular-session buys; the holdings' exits go on) */
export const REGULAR_KEYS: Record<NxtMethod, string> = { rule: 'RULE_REGULAR_TRADING', edge: 'EDGE_REGULAR_TRADING', vwap: 'VWAP_REGULAR_TRADING' };
/** [2026-12-09] every key the 매매 시간 read asks for */
export const NXT_ALL_KEYS: string[] = [
  'ENABLE_NXT_SESSION',
  'ENABLE_NXT_TRADING',
  ...Object.values(NXT_METHOD_KEYS),
  ...Object.values(NXT_PRE_KEYS),
  ...Object.values(REGULAR_KEYS),
];
/** [2026-12-09] (user 2026-12-09) where a key is changed when a screen of its own stores it (with its confirmations, the draft / 적용 of
 *  매매 시간 and the "r003 running" lock of the method switches): such keys are read-only in 설정 > 고급: 전체 설정값. null = editable there */
export function managedKeyNote(key: string): string | null {
  if (key === NXT_KEY) return '위 운용 시간에서 바꿉니다';
  if (NXT_ALL_KEYS.includes(key) || key === DAY_CLOSE_KEY) return '제어 탭 매매 시간에서 바꿉니다';
  const method = [PAPER_KEY, STRATEGY_KEY, PAPER_LOG_ONLY_KEY, RULE_BUY_KEY, RULE_PAPER_MODE_KEY, RULE_VARIANT_KEY, EDGE_LIVE_KEY, VWAP_MODE_KEY, VWAP_LIVE_KEY, AUTO_SELL_KEY, AUTO_SELL_SCOPE_KEY];
  if (method.includes(key)) return '제어 탭 매매 방식에서 바꿉니다';
  if ([...Object.values(RULE_EXIT_KEYS), ...Object.values(VWAP_EXIT_KEYS)].includes(key)) return '제어 탭 청산 방식에서 바꿉니다';
  if ([...Object.values(EDGE_LIVE_LIMIT_KEYS), ...Object.values(VWAP_LIVE_LIMIT_KEYS)].includes(key)) return '제어 탭 실제 주문 한도에서 바꿉니다';
  return null;
}
/** r001 MORNING_NXT_START / REGULAR_START */
export const NXT_OPEN = '08:00';
export const REGULAR_OPEN = '09:00';

/** `get ENABLE_NXT_SESSION` data -> NxtState (null when the key is missing or not a bool) */
export function parseNxt(data: unknown): NxtState | null {
  const values = (data as { values?: Record<string, Record<string, unknown>> } | null)?.values;
  const flag = (v: Record<string, unknown> | undefined): NxtFlag | null =>
    !v || typeof v.effective !== 'boolean'
      ? null
      : {
          effective: v.effective,
          running: typeof v.running === 'boolean' ? v.running : null,
          base: typeof v.base === 'boolean' ? v.base : v.effective,
          has_override: !!v.has_override,
          pending: !!v.pending,
        };
  const main = flag(values?.[NXT_KEY]);
  if (!main) return null;
  const trade = flag(values?.[NXT_TRADE_KEY]);
  const out: NxtState = trade ? { ...main, trade } : main;
  const rule = flag(values?.[NXT_METHOD_KEYS.rule]);
  const edge = flag(values?.[NXT_METHOD_KEYS.edge]);
  const vwap = flag(values?.[NXT_METHOD_KEYS.vwap]);
  if (rule && edge && vwap) out.methods = { rule, edge, vwap };
  // [2026-12-09] 프리 / 정규장 per method - only when the server reports all three of a kind
  const three = (keys: Record<NxtMethod, string>): Record<NxtMethod, NxtFlag> | undefined => {
    const r = flag(values?.[keys.rule]);
    const e = flag(values?.[keys.edge]);
    const v = flag(values?.[keys.vwap]);
    return r && e && v ? { rule: r, edge: e, vwap: v } : undefined;
  };
  const pre = three(NXT_PRE_KEYS);
  const regular = three(REGULAR_KEYS);
  if (pre) out.pre = pre;
  if (regular) out.regular = regular;
  return out;
}

/** [2026-12-09] the method's stored 프리 / 정규장 / 애프터 as the bot will use them (the common NXT switches over 프리 / 애프터). An older
 * server without the 프리 keys: 프리 = 애프터 (one switch then); without the 정규장 keys: 정규장 on */
export function methodSessionsOf(nxt: NxtState | null | undefined, m: NxtMethod): MethodSessions {
  const after = methodNxtOn(nxt, m);
  if (!nxt) return { pre: false, regular: true, after: false };
  const common = nxt.effective && (nxt.trade ? nxt.trade.effective : true);
  return {
    pre: nxt.pre ? common && nxt.pre[m].effective : after,
    regular: nxt.regular ? nxt.regular[m].effective : true,
    after,
  };
}
/** [2026-12-09] the same as the running r003 uses them - null when not known */
export function methodSessionsRunning(nxt: NxtState | null | undefined, m: NxtMethod): MethodSessions | null {
  const after = methodNxtRunning(nxt, m);
  if (!nxt || after === null) return null;
  const common = [nxt.running, nxt.trade ? nxt.trade.running : true];
  const pre = nxt.pre ? (common.some((v) => v === false) ? false : common.some((v) => v === null) ? null : nxt.pre[m].running) : after;
  const regular = nxt.regular ? nxt.regular[m].running : true;
  if (pre === null || regular === null) return null;
  return { pre, regular, after };
}
export const sameSessions = (a: MethodSessions, b: MethodSessions): boolean => a.pre === b.pre && a.regular === b.regular && a.after === b.after;
/** [2026-12-09] 프리 / 정규장 / 애프터 that are on, for a line of text ("없음" = none) */
export function sessionsKo(s: MethodSessions): string {
  return SESSION_KEYS.filter((k) => s[k]).map((k) => SESSION_KO[k]).join(' + ') || '없음';
}
/** [2026-12-09] the keys that store every method's 프리 / 정규장 / 애프터 (all three methods at once - the common switches follow: on
 * when some method trades 프리 or 애프터; the monitoring hours are switched on with them, never off). A server without the 프리 /
 * 정규장 keys gets only what it knows (callers check nxt.pre / nxt.regular first) */
export function sessionChanges(nxt: NxtState, all: Record<NxtMethod, MethodSessions>): Record<string, boolean> {
  const out: Record<string, boolean> = {};
  const methods: NxtMethod[] = ['rule', 'edge', 'vwap'];
  for (const m of methods) {
    out[NXT_METHOD_KEYS[m]] = all[m].after;
    if (nxt.pre) out[NXT_PRE_KEYS[m]] = all[m].pre;
    if (nxt.regular) out[REGULAR_KEYS[m]] = all[m].regular;
  }
  const anyNxt = methods.some((m) => all[m].pre || all[m].after);
  if (nxt.trade) out[NXT_TRADE_KEY] = anyNxt;
  if (anyNxt && !nxt.effective) out[NXT_KEY] = true;
  return out;
}

/** [2026-12-04] the method's stored 매매 시간 includes the NXT sessions. A server without the method keys: every method as the
 * common switch. */
export function methodNxtOn(nxt: NxtState | null | undefined, m: NxtMethod): boolean {
  if (!nxt) return false;
  return nxt.effective && (nxt.trade ? nxt.trade.effective : true) && (nxt.methods ? nxt.methods[m].effective : true);
}
/** [2026-12-04 Codex] the same as the running r003 uses it - null when that is not known (a switch it did not report, none off) */
export function methodNxtRunning(nxt: NxtState | null | undefined, m: NxtMethod): boolean | null {
  if (!nxt) return null;
  const vals = [nxt.running, nxt.trade ? nxt.trade.running : true, nxt.methods ? nxt.methods[m].running : true];
  if (vals.some((v) => v === false)) return false;
  return vals.some((v) => v === null) ? null : true;
}

/** [2026-11-23] Orders go out in the NXT sessions: monitoring includes them AND trading does (a server without the key: as monitoring) */
export function nxtTradingOn(nxt: NxtState | null | undefined): boolean {
  if (!nxt) return true;
  const session = nxt.running ?? nxt.effective;
  return session && (nxt.trade ? (nxt.trade.running ?? nxt.trade.effective) : true);
}

/**
 * Funnel start time for the log engine: blocks before it are counted as "pre-open". Auto mode follows the NXT setting the
 * running r003 uses (or the stored one when it is not running); unknown -> the manual value.
 */
export function resolveSessionOpen(auto: boolean, manual: string, nxt: NxtState | undefined | null): string {
  if (auto && nxt) return (nxt.running ?? nxt.effective) ? NXT_OPEN : REGULAR_OPEN;
  return /^\d{1,2}:\d{2}$/.test(manual || '') ? manual : REGULAR_OPEN;
}

export type RiskProfile = 'conservative' | 'neutral' | 'aggressive';
export const RISK_PROFILES: RiskProfile[] = ['conservative', 'neutral', 'aggressive'];

// ---- command building / parsing --------------------------------------------------------------

export const R016_SCRIPT = 'live_trading/r016_control.py';
/** Server code folder under the remote root (monorepo `real_trading_bot`, server part `AutoBot/`). */
export const SERVER_CODE_SUBDIR = 'real_trading_bot/AutoBot';

export const STATUS_POLL_DEFAULT_SEC = 30;
export const STATUS_POLL_MIN_SEC = 15;
export const STATUS_POLL_HIDDEN_SEC = 120;

/** r016 `status` poll interval in ms: setting (default 30 s, at least 15 s); at least 120 s while the window is not visible. */
export function statusPollMs(statusPollSec: number | undefined, windowVisible: boolean): number {
  const n = Number(statusPollSec);
  const sec = Math.max(STATUS_POLL_MIN_SEC, Number.isFinite(n) && n > 0 ? n : STATUS_POLL_DEFAULT_SEC);
  return (windowVisible ? sec : Math.max(sec, STATUS_POLL_HIDDEN_SEC)) * 1000;
}

/** `<remote root>/real_trading_bot/AutoBot` (trailing slashes of the root removed). */
export function serverCodeDir(remoteRoot: string): string {
  return `${String(remoteRoot || '').replace(/\/+$/, '')}/${SERVER_CODE_SUBDIR}`;
}

/** Characters never sent inside an argument, even though every argument is single-quoted. */
const ARG_FORBIDDEN = /['`;\r\n\0]/;

export function argProblem(arg: string): string | null {
  return ARG_FORBIDDEN.test(arg) ? `허용되지 않는 문자(따옴표 ' · 백틱 · 세미콜론 · 줄바꿈)가 들어 있습니다: ${arg.slice(0, 60)}` : null;
}

/** "autoboth@<windows user>" - only [A-Za-z0-9._-] kept from the user name. */
export function writerName(osUser: string): string {
  const u = String(osUser || '').replace(/[^A-Za-z0-9._-]/g, '') || 'user';
  return `autoboth@${u}`;
}

/**
 * `cd <root>/real_trading_bot/AutoBot && R016_BY=<by> <python> live_trading/r016_control.py <args...>`, every argument single-quoted.
 * Throws when an argument holds a quote, backtick, semicolon or newline (checked before quoting, defence in depth).
 */
export function buildR016Command(remoteRoot: string, pythonPath: string, by: string, args: string[]): string {
  for (const a of [by, ...args]) {
    const p = argProblem(a);
    if (p) throw new Error(p);
  }
  return `cd ${shellQuote(serverCodeDir(remoteRoot))} && R016_BY=${shellQuote(by)} ${shellPath(pythonPath)} ${R016_SCRIPT} ${args.map(shellQuote).join(' ')}`.trimEnd();
}

/** First "{" .. last "}" of stdout (tolerates warnings printed before/after the JSON). */
export function extractJson(out: string): unknown {
  const a = out.indexOf('{');
  const b = out.lastIndexOf('}');
  if (a < 0 || b < a) return undefined;
  try {
    return JSON.parse(out.slice(a, b + 1));
  } catch {
    return undefined;
  }
}

const lastLines = (s: string, n = 3) => s.trim().split('\n').slice(-n).join(' / ').slice(0, 400);

function rejectedText(rej: unknown): string {
  if (!rej || typeof rej !== 'object') return '';
  return Object.entries(rej as Record<string, unknown>)
    .map(([k, v]) => `${k}: ${String(v)}`)
    .join(', ');
}

export function parseR016Output<T = unknown>(out: string, err: string, code: number | null): R016Result<T> {
  const data = extractJson(out) as Record<string, unknown> | undefined;
  const stderr = err || '';
  if (!data || typeof data !== 'object') {
    return { ok: false, rc: code, data: null, stderr, error: `r016 응답에 JSON이 없습니다 (exit=${code}): ${lastLines(stderr || out) || '출력 없음'}` };
  }
  const saysFail = data.ok === false || typeof data.error === 'string';
  const ok = code === 0 && !saysFail;
  let error: string | undefined;
  if (!ok) {
    const rej = rejectedText(data.rejected);
    error =
      (typeof data.error === 'string' && data.error) ||
      (rej && `거부됨 - ${rej}`) ||
      (typeof data.stderr === 'string' && data.stderr.trim()) ||
      (code === 3 ? 'systemctl 실패' : '') ||
      lastLines(stderr) ||
      `exit=${code}`;
  }
  return { ok, rc: code, data: data as T, stderr, error };
}

/** [2026-12-13] (Codex 17th re-review) what the 비상 정지 lock write did, key by key: an older server may store some keys and
 *  refuse another (accepted + rejected in one answer) */
export function emergencyLockText(res: { ok: boolean; error?: string; data?: Partial<SetResult> | null }): string {
  const acc = Object.keys(res.data?.accepted || {});
  const rej = Object.entries(res.data?.rejected || {});
  const parts: string[] = [];
  if (acc.length) parts.push(`잠금 완료 ${acc.join(', ')}`);
  if (rej.length) parts.push(`거부 ${rej.map(([k, why]) => `${k} (${why})`).join(', ')}`);
  if (!res.ok && !rej.length) parts.push(`잠금 실패 (${res.error || '알 수 없는 오류'})`);
  if (res.ok && !acc.length && !rej.length) parts.push('잠금 완료');
  return `신규 실전 매수 ${parts.join(' · ')}`;
}

/** [2026-12-13] (Codex 18th re-review) what a stop left behind, from the status read after it: an r003 outside the service (a
 *  systemd stop does not end it) or a unit still up is still running; no status = not known */
export type StopOutcome = 'stopped' | 'still_running' | 'unknown';
const UP_STATES = ['active', 'activating', 'deactivating'];
export function stopOutcome(after: R016Status | null | undefined): StopOutcome {
  if (!after) return 'unknown';
  const svc = after.service;
  const st = svc?.active_state || '';
  // (Codex 19th re-review) systemd waiting to restart the unit (sub_state auto-restart) is up too, as settle() reads it
  const up = after.running === true || (after.external_r003?.length || 0) > 0 || UP_STATES.includes(st) || svc?.sub_state === 'auto-restart'; // bot-running-read: a stop check of the fresh status
  if (up) return 'still_running';
  // stopped needs proof: running false and a readable service that is down (inactive / failed, both backends); a partial status
  // (no running field / the service not readable / an unknown state) is not known
  const down = after.running === false && !!svc && svc.available !== false && (st === 'inactive' || st === 'failed');
  return down ? 'stopped' : 'unknown';
}
/** the status proves the bot stopped (stopOutcome 'stopped') */
export function knownStopped(s: R016Status | null | undefined): boolean {
  return stopOutcome(s) === 'stopped';
}
/** [2026-12-13] (Codex 21st re-review) what the status after a start / restart proves: running = a readable service that is active
 *  (not waiting to restart) and running not false; stopped = stopOutcome 'stopped'; anything else (transitional / partial) unknown */
export function startOutcome(after: R016Status | null | undefined): 'running' | 'stopped' | 'unknown' {
  if (!after) return 'unknown';
  if (stopOutcome(after) === 'stopped') return 'stopped';
  const svc = after.service;
  // bot-running-read: an older server without the running field still answers active for a running unit
  const up = !!svc && svc.available !== false && svc.active_state === 'active' && svc.sub_state !== 'auto-restart' && after.running !== false;
  return up ? 'running' : 'unknown';
}

/** [2026-12-13] (Codex 16th / 18th re-review) the 비상 정지 lock: every live switch that is on, or not read yet (writing off only locks
 *  new live buys); names marks the unread ones */
export function emergencyLockChanges(items: { key: string; on: boolean; read: boolean }[]): { changes: Record<string, boolean>; names: string[] } {
  const changes: Record<string, boolean> = {};
  const names: string[] = [];
  for (const it of items) {
    if (!it.on && it.read) continue;
    changes[it.key] = false;
    names.push(it.read ? it.key : `${it.key}(확인 안 됨)`);
  }
  return { changes, names };
}

export interface EmergencyApi {
  set: (changes: Record<string, boolean>) => Promise<{ ok: boolean; error?: string; data?: Partial<SetResult> | null }>;
  stop: () => Promise<{ ok: boolean; error?: string; cancelled?: boolean; stopUnconfirmed?: boolean }>;
}
/** [2026-12-13] (Codex 17th / 18th re-review) the 비상 정지 after its confirmations: the lock (a failure does not skip the stop), then
 *  always the stop (the last status may be old); the line says what each part really did */
export async function runEmergencyStop(api: EmergencyApi, changes: Record<string, boolean>): Promise<string> {
  const why = (e: unknown) => (e instanceof Error ? e.message : String(e));
  let lockText = '신규 실전 매수 스위치는 이미 모두 꺼짐';
  if (Object.keys(changes).length) {
    try {
      lockText = emergencyLockText(await api.set(changes));
    } catch (e) {
      lockText = `신규 실전 매수 잠금 실패 (${why(e)})`;
    }
  }
  let stopText: string;
  try {
    const s = await api.stop();
    stopText = s.cancelled ? 'r003 정지는 취소됨' : !s.ok ? `r003 정지 실패: ${s.error || '알 수 없는 오류'}` : s.stopUnconfirmed ? 'r003 정지 요청은 보냄 - 상태로 정지를 확인하지 못함' : 'r003 정지 확인';
  } catch (e) {
    stopText = `r003 정지 실패: ${why(e)}`;
  }
  return `비상 정지: ${lockText} · ${stopText}. 미체결 주문은 주문 창에서 확인하세요.`;
}

/** [2026-12-13] (Codex 18th re-review) what happened to r003 after a watch-list save (main afterWatchlistWrite r003Restart) */
export function watchlistRestartNote(rr: string | undefined, err?: string): string {
  switch (rr) {
    case 'started': return 'r003 을 재시작해 새 감시목록으로 실행 중입니다.';
    case 'failed': return `r003 재시작에 실패했습니다: ${err || '알 수 없는 오류'} - 봇 제어 탭에서 재시작하세요.`;
    case 'unknown': return `r003 상태를 읽지 못해 재시작하지 않았습니다${err ? ` (${err})` : ''} - 봇 제어 탭에서 확인하세요.`;
    case 'unconfirmed': return 'r003 재시작 요청은 보냈지만 상태로 실행을 확인하지 못했습니다 - 봇 제어 탭에서 확인하세요.';
    case 'not_running': return 'r003 이 실행 중이 아니라 다음 실행 때 반영됩니다.';
    case 'busy': return '다른 봇 작업이 진행 중이라 재시작을 묻지 않았습니다 - r003 재시작 후 반영됩니다.';
    default: return 'r003 재시작 후 반영됩니다.';
  }
}

// ---- service buttons / time ------------------------------------------------------------------

export interface ButtonState {
  start: boolean;
  stop: boolean;
  restart: boolean;
  /** why start is disabled (shown as a tooltip) */
  startReason?: string;
}

/**
 * start = !running && no external r003 (guide 2.1); stop/restart = service active. Stop is also allowed while systemd is
 * activating / waiting in auto-restart, so a crash loop can be ended from the app.
 */
export function serviceButtons(s: R016Status | null, busy: boolean, running?: boolean | null): ButtonState {
  if (!s || busy) return { start: false, stop: false, restart: false, startReason: busy ? '작업 진행 중' : '상태 없음' };
  const st = s.service?.active_state || '';
  // [2026-12-13] (Codex 15th re-review) running: the caller's reading (botRunningOf - a status without its running field beside
  // reported running values is the running bot's); without it, status.running as before
  const run = running === undefined ? !!s.running : running === true; // bot-running-read: no reading given - as before
  const ext = (s.external_r003?.length || 0) > 0;
  const avail = s.service?.available !== false;
  let startReason: string | undefined;
  const standby = s.host?.role?.role === 'standby';
  if (!avail) startReason = 'systemd 서비스가 없습니다 (autobot-r003.service 설치 필요)';
  else if (ext) startReason = '서비스 밖에서 r003이 실행 중입니다';
  else if (run) startReason = '이미 실행 중입니다';
  else if (standby) startReason = '이 호스트는 standby 입니다 - 실행하면 primary 로 바꾼 뒤 시작합니다';
  const processBackend = s.service?.backend === 'process';
  return {
    start: avail && !ext && !run,
    // Windows (process backend): stop also ends an r003 started outside the supervisor (there is no other manager there);
    // a running bot without its service state (an older server) can still be stopped / restarted - only through an available
    // service with no r003 outside it (Codex 16th re-review: a systemd stop leaves an outside r003 running, the restart is refused)
    stop: st === 'active' || st === 'activating' || (processBackend && ext) || (!st && run && avail && !ext),
    restart: st === 'active' || (!st && run && avail && !ext),
    startReason,
  };
}

/** Mon-Fri 09:00 <= t < 15:30 using the server's KST ISO string as is (no time-zone conversion). */
/** Current KST time as 'YYYY-MM-DDTHH:MM:SS' (independent of the PC's time zone). */
export function kstNowIso(nowMs: number = Date.now()): string {
  return new Date(nowMs + 9 * 3600 * 1000).toISOString().slice(0, 19);
}

/**
 * How long the main process reuses a server chart/quote answer before asking the server again (each ask starts Python on the
 * Raspberry Pi and may cost KIS calls). Market hours: just under the 10 s chart refresh; outside: values do not change.
 */
/** [2026-11-11] quoteLive 8 s -> 4 s: the chart tab now takes price / best quotes / trades from the tick file, so the KIS quote only
 *  refreshes the 10-level book - 3 KIS calls per 4 s for the viewed symbol stays inside the shared budget next to r003 (~1.6/s of 2/s) */
export const CHART_CACHE_MS = { quoteLive: 4000, quoteNxt: 20000, quoteIdle: 300000, quoteFailed: 20000, daily: 600000, failed: 60000, intradayIdle: 300000 } as const;

export function quoteCacheMs(nowIso: string = kstNowIso()): number {
  return isMarketHours(nowIso) ? CHART_CACHE_MS.quoteLive : isNxtOnlyHours(nowIso) ? CHART_CACHE_MS.quoteNxt : CHART_CACHE_MS.quoteIdle;
}

export function isMarketHours(serverIso: string | undefined): boolean {
  const m = /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})/.exec(serverIso || '');
  if (!m) return false;
  const dow = new Date(Date.UTC(+m[1], +m[2] - 1, +m[3])).getUTCDay();
  if (dow === 0 || dow === 6) return false;
  const hm = +m[4] * 60 + +m[5];
  return hm >= 9 * 60 && hm < 15 * 60 + 30;
}

/** [2026-11-12] NXT pre-market / after-market (Mon-Fri 08:00 - 09:00, 15:30 - 20:00): KRX is closed but NXT symbols trade */
export function isNxtOnlyHours(serverIso: string | undefined): boolean {
  const m = /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})/.exec(serverIso || '');
  if (!m) return false;
  const dow = new Date(Date.UTC(+m[1], +m[2] - 1, +m[3])).getUTCDay();
  if (dow === 0 || dow === 6) return false;
  const hm = +m[4] * 60 + +m[5];
  return (hm >= 8 * 60 && hm < 9 * 60) || (hm >= 15 * 60 + 30 && hm < 20 * 60);
}

export type BotSummary = 'unknown' | 'running' | 'starting' | 'stopping' | 'stopped' | 'failed' | 'external';

export function botSummary(s: R016Status | null, running?: boolean | null): BotSummary {
  if (!s) return 'unknown';
  const st = s.service?.active_state;
  if (st === 'active') return 'running';
  if (st === 'activating') return 'starting';
  if (st === 'deactivating') return 'stopping';
  if (s.external_r003?.length) return 'external';
  if (st === 'failed') return 'failed';
  // [2026-12-13] (Codex 14th re-review) no service state: the caller's shared reading (botRunningOf) when it gives one - a running
  // bot's status is not "stopped", a status that says nothing is not known (no argument: as before)
  if (!st && running === true) return 'running';
  if (!st && running === null) return 'unknown';
  return 'stopped';
}

/** Number of pending-restart items (changed files since the service start). */
export function pendingCount(s: R016Status | null): number {
  if (!s || !s.pending_restart) return 0;
  return Object.values(s.pending || {}).filter((p) => p?.changed_since_start).length;
}

// ---- value editor ----------------------------------------------------------------------------

/** draft value for one key: boolean for bool keys, raw input text for everything else */
export type Draft = boolean | string;

/** The value currently saved for a key: the override when there is one, else the base. */
export function savedValue(k: Pick<SchemaKey, 'base' | 'override' | 'has_override'>): unknown {
  return k.has_override ? k.override : k.base;
}

export function valueToText(type: ValueType, v: unknown): string {
  if (v === null || v === undefined) return type === 'str' ? '' : 'null';
  if (type === 'str' && typeof v === 'string') return v;
  if (typeof v === 'object') return JSON.stringify(v);
  return String(v);
}

export function initialDraft(k: Pick<SchemaKey, 'type' | 'base' | 'override' | 'has_override'>): Draft {
  const v = savedValue(k);
  if (k.type === 'bool') return v === true;
  return valueToText(k.type, v);
}

const STR_FORBIDDEN = /['"`;\\\r\n]/;
const JSON_FORBIDDEN = /['`;\r\n]/;

export type ParseOut = { ok: true; value: unknown } | { ok: false; error: string };

/**
 * Input -> JSON value to send. The app blocks only what is clearly not a value of the type (int with a fraction, text that is not
 * JSON, a dict that is not an object) or what it cannot quote safely; everything else goes to the server, which has the final say
 * (e.g. `true` in an int field is sent and comes back as a `rejected` message).
 */
export function parseDraft(type: ValueType, d: Draft): ParseOut {
  if (type === 'bool') {
    if (typeof d === 'boolean') return { ok: true, value: d };
    if (d === 'true' || d === 'false') return { ok: true, value: d === 'true' };
    return { ok: false, error: 'true / false 만 가능합니다' };
  }
  const text = String(d).trim();
  if (type === 'str') {
    if (STR_FORBIDDEN.test(String(d))) return { ok: false, error: '따옴표 · 백틱 · 세미콜론 · 역슬래시 · 줄바꿈은 쓸 수 없습니다' };
    return { ok: true, value: String(d) };
  }
  if (!text) return { ok: false, error: '값을 입력하세요' };
  if (JSON_FORBIDDEN.test(text)) return { ok: false, error: "작은따옴표(') · 백틱 · 세미콜론 · 줄바꿈은 쓸 수 없습니다" };
  let v: unknown;
  try {
    v = JSON.parse(text);
  } catch {
    if (type === 'int' || type === 'float') return { ok: false, error: '숫자가 아닙니다' };
    return { ok: false, error: 'JSON 형식이 올바르지 않습니다' };
  }
  if (type === 'int' && typeof v === 'number' && (!Number.isInteger(v) || /[.eE]/.test(text))) return { ok: false, error: '정수만 입력할 수 있습니다' };
  if (type === 'list' && !Array.isArray(v)) return { ok: false, error: 'JSON 배열 [ ... ] 이어야 합니다' };
  if (type === 'dict' && (typeof v !== 'object' || v === null || Array.isArray(v))) return { ok: false, error: 'JSON 객체 { ... } 이어야 합니다' };
  return { ok: true, value: v };
}

const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);

export interface Collected {
  changes: Record<string, unknown>;
  errors: Record<string, string>;
}

/** Keys whose draft differs from the saved value (only those go into `set`), plus input errors that block saving. */
export function collectChanges(items: Pick<SchemaKey, 'key' | 'type' | 'base' | 'override' | 'has_override' | 'editable'>[], drafts: Record<string, Draft>): Collected {
  const changes: Record<string, unknown> = {};
  const errors: Record<string, string> = {};
  for (const it of items) {
    if (!(it.key in drafts) || it.editable === false) continue;
    const p = parseDraft(it.type, drafts[it.key]);
    if (!p.ok) {
      errors[it.key] = p.error;
      continue;
    }
    if (!same(p.value, savedValue(it))) changes[it.key] = p.value;
  }
  return { changes, errors };
}

/** ["KEY=<json>", ...] for `r016_control.py set` */
export function setArgs(changes: Record<string, unknown>): string[] {
  return Object.entries(changes).map(([k, v]) => `${k}=${JSON.stringify(v)}`);
}

/** [2026-11-16] r001 *_PCT keys whose value is already in percent (0.5 = 0.5 %), checked against r001 comments / the reasons that
 *  print them ("..._0.435%_LT_0.500%"). Every other *_PCT key is a ratio (0.004 = 0.4 %). */
const PERCENT_UNIT_PCT: RegExp[] = [
  /^GC_VOLATILITY_MIN_ATR_1MIN_PCT$/,
  /^HYBRID_1MIN_TRIGGER_\w+_PCT$/,
  /^TRIPLE_\w+_PCT$/,
  /^ANTI_CHASE_\w+_PCT$/,
  /^(BB_SLOPE_MIN|REBOUND_BB_SLOPE_FLOOR|BB_UPPER_GAP_MIN|CANDLE_GAIN_MIN|CANDLE_GAIN_MAX|BB_MID_CHASE_MAX_GAP)_PCT$/,
  /^UPTREND_CONT_\w+_PCT$/,
  /^GAPDIP_\w+_PCT$/,
  /^(BUY_CONFIRM_MAX_PRICE_DRIFT|BUY_ORDER_REPRICE_MAX_CHASE|PRIOR_DAY_WARMUP_MAX_BASE_DIFF)_PCT$/,
  /^V2_\w+_PCT$/,
  // [2026-11-27] exits / guards entered in percent: VWAP trade, the Edge AI exits of the control tab, the rule strategy's exit bounds
  /^VWAP_\w+_PCT$/,
  /^EDGE_ONLY_(TP|SL)_PCT$/,
  /^RULE_EXIT_(TP|SL)_PCT$/,
  // [2026-12-25] (agy P3) VRM_VWAP_SLOPE_MIN_PCT / VRM_TURNOVER_MIN_PCT / VRM_MAX_SPREAD_PCT: percent (0.15 = 0.15 %)
  /^VRM_\w+_PCT$/,
  // [2026-12-25] (user: "3.5 (350.00%)") percent keys the list missed - checked against r001 comments / r011 tick_cost_over (x 100):
  // the rule / Edge AI adaptive exit steps (r024, 2 = 2 %), the Edge AI extra exits / paper exits / crash-open guard, the tick cost caps,
  // the market-regime relative-strength bypass (%p) and the swing paper book
  /^(RULE|EDGE)_ADAPTIVE_\w+_PCT$/,
  /^EDGE_EXIT_(TP|SL)_PCT$/,
  /^EDGE_PAPER_\w+_PCT$/,
  /^EDGE_CRASH_OPEN_\w+_PCT$/,
  /^(EDGE_MAX_TICK|\w+_SELECT_MAX_TICK|TICK_COST_MAX|TICK_COST_SHADOW_MAX)_PCT$/,
  /^MARKET_REGIME_RS_BYPASS_PCT$/,
  /^SWING_\w+_PCT$/,
  /^LAST_STOP_LOSS_PCT$/, // [2026-12-30]
];

export function isPercentUnitKey(key: string): boolean {
  return PERCENT_UNIT_PCT.some((re) => re.test(key));
}

/** [2026-11-27] per-condition applied / not applied of the rule trade (server r001 BUY_CONDITION_OFF, r005.buy_condition_state) */
export const BUY_CONDITION_OFF_KEY = 'BUY_CONDITION_OFF';
export type CondApply = 'on' | 'off' | 'record';
export const COND_APPLY_KO: Record<CondApply, string> = { on: '적용', off: '미적용', record: '기록만' };
export interface CondApplyInfo {
  /** null = the server does not say (older server): nothing is claimed */
  stored: CondApply | null;
  running: CondApply | null;
  /** the running bot does something else than the stored settings say: applied after an r003 restart */
  restartPending: boolean;
  switchable: boolean;
  /** switched off as a whole (BUY_CONDITION_OFF) - as opposed to "its own settings make it pass" */
  offByList: boolean;
  /** the server says it cannot be switched off (switchable === false); false when the server says nothing about it */
  locked: boolean;
  /** the row comes from the server's live `conditions` answer (it carries apply_running, even null) - only then it may be edited */
  editable: boolean;
  /** the settings inside the condition that make it block nothing */
  offBySettings: string[];
  lockedReason: string | null;
  prep: boolean;
}
export function condApplyInfo(c: object): CondApplyInfo {
  return condApplyOf(c as { apply?: CondApply; apply_running?: CondApply | null; off_by?: string[]; switchable?: boolean; locked_reason?: string | null; prep?: boolean });
}
function condApplyOf(c: { apply?: CondApply; apply_running?: CondApply | null; off_by?: string[]; switchable?: boolean; locked_reason?: string | null; prep?: boolean }): CondApplyInfo {
  const stored = c.apply === 'on' || c.apply === 'off' || c.apply === 'record' ? c.apply : null;
  const running = c.apply_running === 'on' || c.apply_running === 'off' || c.apply_running === 'record' ? c.apply_running : null;
  const offBy = Array.isArray(c.off_by) ? c.off_by.map(String) : [];
  return {
    stored,
    running,
    restartPending: stored !== null && running !== null && stored !== running,
    switchable: stored !== null && c.switchable === true,
    locked: stored !== null && c.switchable === false,
    editable: stored !== null && c.switchable === true && 'apply_running' in c,
    offByList: offBy.includes(BUY_CONDITION_OFF_KEY),
    offBySettings: offBy.filter((x) => x !== BUY_CONDITION_OFF_KEY),
    lockedReason: typeof c.locked_reason === 'string' && c.locked_reason ? c.locked_reason : null,
    prep: c.prep === true,
  };
}
/** [Codex round 3] one condition switched by the SERVER inside its write lock, from the list stored at that moment:
 *  `set BUY_CONDITION_SWITCH={"no": N, "apply": bool}` (r016). The app never sends the whole list. */
export const BUY_CONDITION_SWITCH_KEY = 'BUY_CONDITION_SWITCH';
export const buyConditionSwitch = (no: number, apply: boolean): Record<string, unknown> => ({ [BUY_CONDITION_SWITCH_KEY]: { no, apply } });

/** the BUY_CONDITION_OFF list after switching condition `no` on (apply = true) or off - sorted, no duplicates (display only) */
export function nextBuyConditionOff(current: number[] | undefined, no: number, apply: boolean): number[] {
  const set = new Set((current || []).filter((n) => Number.isInteger(n)));
  if (apply) set.delete(no);
  else set.add(no);
  return [...set].sort((a, b) => a - b);
}

/** "= 0.40%" next to *_PCT values: ratio keys (0.004) x 100, percent-unit keys (0.5 = 0.5 %) as they are */
export function pctHint(key: string, v: unknown): string {
  if (!/_PCT$/.test(key) || typeof v !== 'number' || !Number.isFinite(v)) return '';
  return isPercentUnitKey(key) ? `= ${+v.toFixed(4)}%` : `= ${(v * 100).toFixed(2)}%`;
}

export function fmtValue(v: unknown): string {
  if (v === undefined) return '-';
  if (v === null) return 'null';
  if (typeof v === 'object') return JSON.stringify(v);
  return String(v);
}

/** "set ENABLE_X true->false, Y 1->2" style one-liner of a history row */
export function historyText(r: HistoryRow): string {
  const ch = r.changes || {};
  const parts = Object.entries(ch).map(([k, v]) => {
    if (v && typeof v === 'object' && !Array.isArray(v) && ('from' in v || 'to' in v)) {
      const o = v as { from?: unknown; to?: unknown };
      return `${k} ${fmtValue(o.from)}->${fmtValue(o.to)}`;
    }
    if (k === 'codes' && Array.isArray(v)) return `${v.length}종목`;
    return `${k}=${fmtValue(v)}`;
  });
  return parts.join(', ');
}

// ---- data jobs (r021 via r016 `job`) / doctor - 2026-11-10 --------------------------------------

export const JOB_NAMES = ['postclose', 'collect', 'history', 'scan', 'edge_ai', 'universe', 'backfill', 'archive', 'unarchive'];

export interface JobStep {
  name: string;
  argv: string[];
  /** skipped [2026-11-11]: the apply step found no picks of this run (note says why) */
  state: 'running' | 'done' | 'failed' | 'stopped' | 'skipped';
  note?: string;
  rc: number | null;
  started_at: string;
  finished_at: string | null;
  /** [2026-12-05] backfill: the day this step collected */
  date?: string;
}

export interface JobRun {
  name: string;
  title: string;
  /** running | done | done_with_errors | failed | stopped */
  state: string;
  pid: number;
  by: string;
  run_id?: string | null;
  started_at: string;
  finished_at: string | null;
  rc: number | null;
  /** [2026-11-11] collect / scan / apply = the pipeline steps that were selected (older state files: keep_watchlist);
   *  scheduled = started by the app's scheduler (r021 --scheduled; undefined in older state files) */
  args: { date: string; workers: number | null; edge_ai: boolean; collect?: boolean; scan?: boolean; apply?: boolean; keep_watchlist?: boolean; email?: boolean; scheduled?: boolean; since?: string; days?: number | null; dates?: string[]; edge_only?: boolean };
  log: string;
  steps: JobStep[];
  error: string | null;
  /** [2026-11-11] e.g. "apply skipped: no picks ..." - the job is done, but r004 was not written */
  note?: string | null;
}

export interface JobList {
  ok: boolean;
  running: { pid: number | null; started_at: string | null; name: string | null; run_id?: string | null } | null;
  jobs: { name: string; title: string; steps: string[]; last: JobRun | null }[];
  generated_at: string;
}

export interface JobLog {
  ok: boolean;
  name: string;
  log: string | null;
  lines: string[];
  state?: string;
}

export interface JobStartOpts {
  date?: string;
  workers?: number;
  edgeAi?: boolean;
  tradingDayOnly?: boolean;
  /** [2026-11-11] postclose / scan steps - false skips the step (r021 --no-collect / --no-scan / --no-apply); undefined = on.
   *  collect = g001 + g025, scan = g002 (picks files only), apply = r004 <- picks (r016 watchlist apply) */
  collect?: boolean;
  scan?: boolean;
  apply?: boolean;
  /** [2026-11-11] mail the picks of the scan step (r021 --email -> g002 --notify-email, the host's ~/.mail/mail_config.json) */
  email?: boolean;
  /** scheduler: no confirmation dialog */
  noConfirm?: boolean;
  /** [2026-12-05] backfill: first day of the range (date = the last one) */
  since?: string;
  /** [2026-12-05] backfill: at most this many uncollected days, the most recent first (undefined = all) */
  days?: number;
  /** [2026-12-06] backfill: only the codes Edge AI retraining reads (r021 --edge-only, about 300 a day, no g025 history) */
  edgeOnly?: boolean;
}

/** [2026-12-05] r016 `job missing --since A --date B`: trading days of the range without g001's collected marker (newest first;
 *  weekends / r014 closed days / today and later left out). partial = folder already holds 10-second files (g001 resumes).
 *  [2026-12-06] incomplete = date -> failed-symbol count: the collected marker is there but _g001_done.json still counts failed
 *  codes, so the day is listed too (g001 refetches only those) */
export interface JobMissingInfo {
  ok: boolean;
  since?: string;
  until?: string;
  trading_days?: number;
  dates: string[];
  partial: string[];
  incomplete?: Record<string, number>;
  /** [2026-12-06] days collected for Edge AI only (g001 --codes-file): still missing for a full collection */
  edge_only?: string[];
  /** [2026-12-07] days g063 packed: counted as collected (never collected again) */
  archived?: string[];
  error?: string;
}

/** [2026-11-11] r016 `job data --date D`: what <runtime>/data/D holds (g001 files, the collected list, the g002 picks) and how
 *  the r004 watchlist relates to those picks (applied = same code set) */
export interface JobDataInfo {
  ok: boolean;
  date: string;
  dir: string;
  exists: boolean;
  /** at least one *_10s.txt - g002 can run on this date */
  scannable: boolean;
  collected: boolean;
  collected_count: number;
  files_10s: number;
  files_daily: number;
  data_mtime: string | null;
  picks: WatchEntry[] | null;
  picks_file: string;
  picks_mtime: string | null;
  scan_log_mtime: string | null;
  /** [2026-12-07] g063 packed the day's stock files (unarchive restores them) */
  archived?: boolean;
  r004?: { scan_date: string | null; same_codes: boolean; applied: boolean; count: number; mtime: string | null };
  generated_at: string;
  error?: string;
}

/** [2026-11-17] r016 `job dates` - every <runtime>/data/YYYYMMDD folder (newest first) and what it holds */
export interface JobDateRow {
  date: string;
  /** g001 finished (_D_collected.txt) */
  collected: boolean;
  /** at least one *_10s.txt */
  scannable: boolean;
  /** g002 picks file (_D_picks.txt) */
  picks: boolean;
  /** [2026-12-07] g063 packed the day's stock files (_archive_D.tar.gz) - undefined from an older server */
  archived?: boolean;
}

export interface JobDatesInfo {
  ok: boolean;
  dir?: string;
  dates: JobDateRow[];
  generated_at?: string;
  error?: string;
}

export interface DoctorReport {
  ok: boolean;
  problems: string[];
  generated_at: string;
  host: HostInfo;
  python: string;
  executable: string;
  packages: Record<string, string | null>;
  code: { dir: string; commit: string | null };
  open_trading_api: { path: string; exists: boolean; commit: string | null };
  kis_config: { dir: string; devlp_yaml: boolean; token_today: boolean };
  runtime: { root: string; exists: boolean };
}

export const JOB_STATE_LABEL: Record<string, string> = {
  running: '실행 중',
  done: '완료',
  done_with_errors: '완료 (일부 실패)',
  failed: '실패',
  stopped: '정지됨',
  skipped: '건너뜀',
};

/** "HH:MM" -> minutes after midnight (NaN when malformed) */
export function hmMinutes(hm: string): number {
  const m = /^(\d{1,2}):(\d{2})$/.exec(String(hm || '').trim());
  return m ? +m[1] * 60 + +m[2] : NaN;
}

/** this PC's local date as YYYYMMDD (the notebook runs on KST like r003's datetime.now()) */
export function localYmd(d: Date = new Date()): string {
  return `${d.getFullYear()}${String(d.getMonth() + 1).padStart(2, '0')}${String(d.getDate()).padStart(2, '0')}`;
}

/**
 * [2026-11-12] Host date check: which day the app should switch to, or null to stay.
 * - a live session always follows the host's today
 * - a session that shows the day that was "today" until now (opened before the first check, or loaded once while the host date
 *   was stale) follows too; a past day picked by the user stays
 */
export function dayRollTarget(prevToday: string | undefined, today: string, sessionDate: string, live: boolean): string | null {
  if (!/^\d{8}$/.test(today) || sessionDate === today) return null;
  if (live) return today;
  return prevToday && prevToday !== today && sessionDate === prevToday ? today : null;
}

/**
 * Post-close scheduler: run once per day at/after `at` (local time) on Mon-Fri - the job itself skips closed days
 * (--trading-day-only). `lastYmd` = the day it last started.
 */
export function postcloseDue(now: Date, at: string, lastYmd: string | undefined): boolean {
  const dow = now.getDay();
  if (dow === 0 || dow === 6) return false;
  const t = hmMinutes(at);
  if (!Number.isFinite(t)) return false;
  return now.getHours() * 60 + now.getMinutes() >= t && lastYmd !== localYmd(now);
}

/** Tick collector window on this PC (Mon-Fri 07:55-19:55): r016 `collector start` checks the exact calendar itself.
 *  [2026-11-12] was 08:40-15:35 - g011 now also records NXT executions (08:00-20:00, r001 TICK_COLLECT_NXT); a server that
 *  collects KRX only refuses the start outside its own window, which costs nothing.
 *  [2026-11-20] `nxt` false (운용 시간 = 정규장만): 08:45-15:35 - g011 records KRX only then */
export function collectorWindow(now: Date, nxt = true): boolean {
  const dow = now.getDay();
  if (dow === 0 || dow === 6) return false;
  const m = now.getHours() * 60 + now.getMinutes();
  return nxt ? m >= 7 * 60 + 55 && m < 19 * 60 + 55 : m >= 8 * 60 + 45 && m < 15 * 60 + 35;
}

/** [2026-11-20] 운용 시간: true = the NXT sessions too (08:00 - 20:00), false = the regular session only (09:00 - 15:30).
 *  The running r003's value first, else the saved one; unknown (not read yet) = true, the r001 default */
export function nxtSessionOn(nxt: NxtState | null | undefined): boolean {
  return nxt ? (nxt.running ?? nxt.effective) : true;
}

/** [2026-11-20] post-close job time for the 운용 시간 setting */
export function postcloseAt(s: { postcloseTime: string; postcloseTimeRegular?: string }, nxt: boolean): string {
  return nxt ? s.postcloseTime : s.postcloseTimeRegular || POSTCLOSE_REGULAR_DEFAULT;
}
export const POSTCLOSE_REGULAR_DEFAULT = '15:40';
export const POSTCLOSE_NXT_DEFAULT = '20:05';   // [2026-11-23] 20:10 -> 20:05 (user)

/**
 * Cross-host guard before starting r003 on `self` (decision only; the main process does the calls).
 *  - other host unknown (no SSH settings / not reachable): ask the user
 *  - other host runs r003: refuse
 *  - other host primary (or no role file): switch it to standby first
 */
export type PeerDecision = { action: 'refuse'; reason: string } | { action: 'ask'; reason: string } | { action: 'standby' } | { action: 'ok' };

export function peerDecision(peer: R016Status | null, peerError: string | undefined, peerLabel: string): PeerDecision {
  if (!peer) return { action: 'ask', reason: `${peerLabel} 상태를 확인하지 못했습니다${peerError ? ` (${peerError})` : ''}.` };
  if (peer.running || (peer.external_r003?.length || 0) > 0) { // bot-running-read: the other host (no running values) - true refuses, no field asks below
    return { action: 'refuse', reason: `${peerLabel}에서 r003이 실행 중입니다. 같은 계좌를 두 곳에서 동시에 매매할 수 없으니 ${peerLabel}의 r003을 먼저 정지하세요.` };
  }
  // [2026-12-13] (Codex 15th re-review) a status without its running field does not say the other host is stopped: ask
  if (typeof peer.running !== 'boolean') return { action: 'ask', reason: `${peerLabel} r003 실행 여부를 확인하지 못했습니다 (상태에 실행 여부 없음).` };
  if (peer.host && peer.host.role.role === 'standby') return { action: 'ok' };
  return { action: 'standby' };
}

// ---- watchlist -------------------------------------------------------------------------------

export const WATCH_MAX = 100;

/** Per-row input errors (index -> message) and list-level errors. */
export function checkWatchRows(rows: WatchEntry[]): { rows: Record<number, string>; list?: string } {
  const out: Record<number, string> = {};
  const seen = new Map<string, number>();
  rows.forEach((r, i) => {
    const code = r.code.trim();
    if (!/^\d{6}$/.test(code)) out[i] = '코드는 숫자 6자리';
    else if (/[,;\r\n'"`\\]/.test(r.name)) out[i] = '이름에 쉼표 · 세미콜론 · 따옴표 · 줄바꿈은 쓸 수 없습니다';
    else if (seen.has(code)) out[i] = `중복 (${seen.get(code)! + 1}행과 같은 코드)`;
    if (/^\d{6}$/.test(code) && !seen.has(code)) seen.set(code, i);
  });
  const list = rows.length > WATCH_MAX ? `최대 ${WATCH_MAX}종목까지 저장할 수 있습니다 (현재 ${rows.length})` : undefined;
  return { rows: out, list };
}

/** stdin body for `watchlist set --stdin`: one "code,name" (or "code") per line */
export function watchlistStdin(rows: WatchEntry[]): string {
  return rows.map((r) => (r.name.trim() ? `${r.code.trim()},${r.name.trim()}` : r.code.trim())).join('\n') + '\n';
}


// ---- [2026-11-16] tick collector management (r016 collector detail / stop / extra / prune) ----
export interface TickFileInfo {
  size: number;
  mtime: string;
  /** first / last trade time HHMMSS */
  first: string | null;
  last: string | null;
  rows_est: number;
}
export type CollectorRole = 'watch' | 'extra' | 'scan' | 'file_only';
export interface CollectorSymbol {
  code: string;
  name: string;
  role: CollectorRole;
  planned: boolean;
  nxt_keep: boolean;
  krx: TickFileInfo | null;
  nxt: TickFileInfo | null;
  /** seconds since the KRX file was last written */
  idle_s: number | null;
  stale: boolean;
}
export interface TickExtra {
  codes: string[];
  updated_at: string | null;
  by: string | null;
  path?: string;
}
export interface CollectorDetail {
  ok: boolean;
  error?: string;
  date: string;
  today: boolean;
  generated_at: string;
  status: (NonNullable<R016Status['collector']> & { stale?: { code: string; last_write: string | null }[]; ticks_dir?: string }) | null;
  window: { ok: boolean; reason: string };
  role?: { role?: string; note?: string };
  config: Record<string, unknown>;
  extra: TickExtra;
  scan_date: string;
  watch: string[];
  plan: {
    codes: string[];
    roles: Record<string, string[]>;
    nxt_codes: number;
    nxt_keep: string[];
    subscribed: { at: string; krx: number | null; nxt: number | null } | null;
    starts: number;
    reconnects: number;
    errors: number;
    start?: string;
    start_note?: string;
  };
  events: { ts: string; kind: string; text: string }[];
  symbols: CollectorSymbol[];
  days: { date: string; krx: number; nxt: number; size: number }[];
  total_size: number;
  day_count: number;
  disk: { total: number; free: number } | null;
  ticks_dir: string;
  prune_min_keep_days: number;
}
export interface CollectorPrune {
  ok: boolean;
  error?: string;
  keep_days: number;
  apply: boolean;
  delete: { date: string; size: number }[];
  free_bytes: number;
  removed?: string[];
  errors?: string[];
}

/** a KIS stock code as r016 `collector extra` accepts it (6 characters, digits / capital letters) */
export function validTickCode(c: string): boolean {
  return /^[0-9A-Z]{6}$/.test(c);
}

/** "005930, 000660 7660" -> ["005930", "000660", "007660"] (zero-padded, upper case, duplicates removed) and the bad tokens */
export function parseTickCodes(text: string): { codes: string[]; bad: string[] } {
  const codes: string[] = [];
  const bad: string[] = [];
  for (const raw of text.split(/[\s,;]+/)) {
    const t = raw.trim().toUpperCase();
    if (!t) continue;
    const c = t.padStart(6, '0');
    if (!validTickCode(c)) bad.push(raw.trim());
    else if (!codes.includes(c)) codes.push(c);
  }
  return { codes, bad };
}

/** 1.2 GB / 345 MB / 12 KB */
export function fmtBytes(n: number | null | undefined): string {
  if (n === null || n === undefined || !Number.isFinite(n)) return '-';
  if (n >= 1024 ** 3) return `${(n / 1024 ** 3).toFixed(1)} GB`;
  if (n >= 1024 ** 2) return `${Math.round(n / 1024 ** 2).toLocaleString('ko-KR')} MB`;
  if (n >= 1024) return `${Math.round(n / 1024)} KB`;
  return `${n} B`;
}

export type DailyLossLevel = 'off' | 'ok' | 'warn' | 'danger' | 'breached';

export interface DailyLossGauge {
  enabled: boolean;
  limitKrw: number;
  realizedKrw: number;
  unrealizedKrw: number;
  effectivePnlKrw: number;
  lossUsedKrw: number;
  remainingKrw: number;
  ratio: number;
  pct: number;
  level: DailyLossLevel;
}

/** Read-only progress gauge against r001 DAILY_LOSS_LIMIT_KRW. */
export function dailyLossGauge(params: {
  realizedKrw: number;
  unrealizedKrw: number;
  includeUnrealized: boolean;
  limitKrw: number;
  enabled: boolean;
}): DailyLossGauge {
  const realizedKrw = Number.isFinite(params.realizedKrw) ? params.realizedKrw : 0;
  const unrealizedKrw = Number.isFinite(params.unrealizedKrw) ? params.unrealizedKrw : 0;
  const effectivePnlKrw = params.includeUnrealized ? realizedKrw + unrealizedKrw : realizedKrw;
  const limitKrw = Number.isFinite(params.limitKrw) && params.limitKrw > 0 ? params.limitKrw : 0;
  const enabled = !!params.enabled && limitKrw > 0;
  const lossUsedKrw = Math.max(0, -effectivePnlKrw);
  const remainingKrw = enabled ? Math.max(0, limitKrw - lossUsedKrw) : 0;
  const pct = enabled ? (lossUsedKrw / limitKrw) * 100 : 0;
  const ratio = enabled ? Math.min(1, lossUsedKrw / limitKrw) : 0;
  const level: DailyLossLevel = !enabled ? 'off' : pct >= 100 ? 'breached' : pct >= 85 ? 'danger' : pct >= 60 ? 'warn' : 'ok';
  return { enabled, limitKrw, realizedKrw, unrealizedKrw, effectivePnlKrw, lossUsedKrw, remainingKrw, ratio, pct, level };
}

export interface LocalEnvStatus {
  root: string;
  rootExists: boolean;
  gitAvailable: boolean;
  pythonSpec: string;
  repo: {
    exists: boolean;
    isGit: boolean;
    branch: string;
    commit: string;
    dirty: boolean;
    remote: string;
  };
  kisRepo: {
    exists: boolean;
    commit: string;
  };
  venv: {
    exists: boolean;
    python: string;
    reqSynced: boolean;
  };
  runtime: {
    exists: boolean;
    role: string;
    hasData: boolean;
  };
  kisConfig: {
    exists: boolean;
    path: string;
  };
  r003Running: boolean;
}

export interface LocalSyncOptions {
  root: string;
  python?: string;
  repoUrl?: string;
  kisRepoUrl?: string;
  branch?: string;
  githubToken?: string;
  updateKis?: boolean;
  forcePip?: boolean;
}

export interface LocalSyncStep {
  name: string;
  ok: boolean;
  detail: string;
}

export interface LocalSyncResult {
  ok: boolean;
  action: 'bootstrap' | 'update';
  steps: LocalSyncStep[];
  beforeCommit?: string;
  afterCommit?: string;
  pipRan?: boolean;
  error?: string;
  status?: LocalEnvStatus;
}

export interface LocalPrereqMissing {
  id: 'git' | 'python';
  label: string;
  installCmd: string;
  detail: string;
}

export interface LocalManualNotice {
  id: 'kis_config' | 'runtime_data' | 'standby_role';
  severity: 'warn' | 'info';
  title: string;
  detail: string;
  path?: string;
}

export function localSetupPrereqs(status: LocalEnvStatus): LocalPrereqMissing[] {
  const out: LocalPrereqMissing[] = [];
  if (!status.gitAvailable) {
    out.push({
      id: 'git',
      label: 'Git 미설치',
      installCmd: 'winget install Git.Git',
      detail: 'GitHub 코드 동기화·클론에 필요합니다. 설치 후 [다시 확인]을 누르세요.',
    });
  }
  if (!status.pythonSpec) {
    out.push({
      id: 'python',
      label: 'Python 3.12+ 미설치',
      installCmd: 'winget install Python.Python.3.12',
      detail: 'r003 봇 실행 및 venv 생성에 Python 3.12 이상이 필요합니다.',
    });
  }
  return out;
}

export function localManualNotices(status: LocalEnvStatus): LocalManualNotice[] {
  const out: LocalManualNotice[] = [];
  if (!status.kisConfig.exists) {
    out.push({
      id: 'kis_config',
      severity: 'warn',
      title: 'KIS 인증 파일 수동 준비 필요 (kis_devlp.yaml)',
      detail: '보안상 설치파일과 GitHub에 포함되지 않습니다. 기존 PC에서 복사하거나 [KIS 설정 가져오기]를 실행하세요.',
      path: status.kisConfig.path,
    });
  }
  if (status.runtime.exists && !status.runtime.hasData) {
    out.push({
      id: 'runtime_data',
      severity: 'info',
      title: '과거 데이터 폴더(runtime/data) 비어 있음',
      detail: '종목 선별(g002)을 이 PC에서 실행하려면 이전 거래일 데이터가 필요합니다. [데이터 작업] 탭에서 수집하거나 기존 PC에서 복사하세요.',
    });
  }
  if (status.runtime.exists && status.runtime.role === 'standby') {
    out.push({
      id: 'standby_role',
      severity: 'info',
      title: '호스트 역할이 대기(standby) 상태입니다',
      detail: '다중 PC 동시 실주문 방지를 위한 기본값입니다. 이 PC에서 실거래할 때만 주 호스트(primary)로 전환하세요.',
    });
  }
  return out;
}
