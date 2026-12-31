/*
 * Update log
 * - [2026-12-24] type=feat - (user) 구성 적용 확인 창: 구성 방식 unified (4개 방식 공통 40) 설명, 공통 구성에서는 방식 간 겹침 경고 생략
 * - [2026-12-13] type=feat - (Codex 39th re-review) R016Client.place / placeId(): where commands run without the connection number
 * - [2026-12-13] type=feat - (Codex 29th re-review, user 2026-12-13 A: connection pinning) R016Client.sessionId(): the connection a
 *   call goes over (SSH session number + target / local paths, set by the app). Every call that is not a read (isR016Read) is
 *   pinned to the connection at the call - not sent when it leaves the queue on another one (SESSION_CHANGED); opts.pin = the
 *   connection a caller decided on earlier (before its confirmation). Status answers of another connection than their read
 *   started on are not applied; a watch-list write is pinned from before its confirmation through its collector / r003
 *   follow-ups
 * - [2026-12-13] type=fix - (Codex 28th re-review) every decision read (freshStatus: before a verb, settle, the start check) takes a
 *   newer successful status applied meanwhile over its own older answer (lastOkSeq - an error shown after it does not hide it);
 *   a start / restart refused at the queue returns at once (no settle); the restart re-check passes its failure on; the
 *   watch-list restart is pinned to the connection the list was written on (service pin); beforeStart gets the send guard
 *   (the cross-host role write on this host is not sent on another connection either)
 * - [2026-12-13] type=fix - (Codex 27th re-review) a start / restart is refused when it leaves the queue on another connection than
 *   its checks (R016RunOpts.guard + hostId); ownRead(): the read before a verb and the restart re-check take a newer status
 *   shown meanwhile over their own older answer, and report their own failure (a forced read keeps its error by its number)
 * - [2026-12-13] type=fix - (Codex 26th re-review) a restart that requires a running bot reads it again right before the command
 *   (after the confirmations / the cross-host guard); the reads after a verb count only on the same connection (hostId: a
 *   reconnect in between = not confirmed, start and stop); the read before a verb reports its own failure (a timeout is not
 *   shown as an older error)
 * - [2026-12-13] type=fix - (Codex 25th re-review) service() reads the bot before the verb with a read of its own (never one started
 *   earlier: the watch-list restart behind its dialog must not restart a bot stopped meanwhile on an older running true); a
 *   start whose reads lost the connection / host is unconfirmed even when the status shows an exit; the start check takes one
 *   clock reading per step
 * - [2026-12-13] type=fix - (Codex 24th re-review) the start check: a read before the window end is bounded by the end (the last read
 *   keeps its 1 s); a disconnect / host switch right after the settle read leaves the start unconfirmed
 * - [2026-12-13] type=fix - (Codex 23rd re-review) ExecFn fromCall (a deadline read counts the SSH channel wait; any other command
 *   keeps its limit from the channel); the start check observes to the end of its window (last read at the window end, bounded
 *   by SETTLE_POLL_MS more) and a disconnect / host switch at its last read leaves it unconfirmed
 * - [2026-12-13] type=fix - (Codex 22nd re-review) a forced read (after a verb) is never shared - later callers start their own;
 *   its answer arriving past its deadline is not applied; the start check plans its reads inside the window (the last one gets
 *   what is left, none after it), a disconnect during it leaves the start unconfirmed
 * - [2026-12-13] type=fix - (Codex 21st re-review) R016RunOpts.deadline: a call past it is not run (checked when it leaves the queue)
 *   and its timeout ends at it - the reads after a verb leave no read running past the settle time, and one past it is no longer
 *   joined by the next caller; a start is confirmed by startOutcome (active, not auto-restart) - transitional to the end or the last
 *   check read failing -> startUnconfirmed; an error shown counts in the read order too (an older success does not clear it)
 * - [2026-12-13] type=fix - (Codex 20th re-review) the reads after a verb start their own status call (refreshStatus force) instead of
 *   waiting behind one queued in the background lane, each bounded by the settle deadline; an answer older than one already shown is
 *   not applied. A start / restart is judged by the status after it: up -> started, proven stopped -> exitedAfterStart, not known ->
 *   startUnconfirmed (watch-list r003Restart 'unconfirmed')
 * - [2026-12-13] type=fix - (Codex 19th re-review) settle() first waits out a status read already in flight (started before the verb,
 *   it would describe the bot before it) and reads again; a start / restart the bot ended right away answers exitedAfterStart, and the
 *   watch-list restart reports it as failed (was "started")
 * - [2026-12-13] type=fix - (Codex 18th re-review) a stop is judged by the status after it (stopOutcome): an r003 outside the service or
 *   a unit still up -> not ok "아직 실행 중"; no status -> ok with stopUnconfirmed ("정지 확인 불가"); a bot known stopped before the
 *   stop skips the market-hours confirmation (the stop is still sent) and its lastAction says it was stopped already
 * - [2026-12-13] type=fix - (Codex 17th re-review) requireRunning tells "not running" (status.running false) from "not known" (no
 *   status / no running field): notKnown -> the watch-list result says r003Restart 'unknown' (was not_running)
 * - [2026-12-13] type=fix - (Codex 16th re-review) right after a service verb the stored running values may be the previous run's, so
 *   the restart guard (requireRunning), the watch-list restart offer and the start check (exitAfterStart) read the fresh status alone
 *   (botRunningOf({ status }): only running true proves a run; was state's values beside it). A stop goes on when the status read
 *   fails (emergency stop): the market-hours confirmation then uses this PC's KST clock
 * - [2026-12-13] type=fix - (Codex 15th re-review) the restart after a watch-list change and its result read the bot through
 *   botRunningOf (state's running values + the fresh status): a status without its running field beside reported running values is
 *   running (was not_running); a status that says nothing is 'unknown'. botRunning() for the scheduler / keep-awake; the start check
 *   (exitAfterStart) reads it the same way
 * - [2026-12-13] type=fix - (Codex 14th re-review) the bot running / stopped / not known from botRunningOf (shared/strategy): a status
 *   without its running field beside reported running values is the running bot's, as the cards / the summary (was !!status.running)
 * - [2026-12-09] type=feat - refreshNxt / refreshPaper read NXT_ALL_KEYS (+ *_NXT_PRE_TRADING / *_REGULAR_TRADING, user 2026-12-09)
 * - [2026-12-07] type=feat - ctl:jobStart unarchive -> r016 job start unarchive --since A --date B (raw data restore, g063)
 * - [2026-12-06] type=feat - refreshPaper no longer reads EDGE_ONLY_TP_PCT / SL_PCT / HORIZON_MIN (deleted on the server, user 2026-12-06)
 * - [2026-12-06] type=feat - ctl:jobMissing / ctl:jobStart edgeOnly -> r016 --edge-only (backfill: Edge AI 학습 종목만, user 2026-12-06)
 * - [2026-12-04] type=feat - refreshNxt / refreshPaper read RULE_ / EDGE_ / VWAP_NXT_TRADING too (매매 시간 per method, user 2026-12-04)
 * - [2026-12-01] type=perf - (user 2026-12-01: a 매매 방식 switch took ~20 s to apply) R016Client runs the market-data reads
 *   (`bars` / `quote`: a KIS call each, 1.5 ~ 10 s, asked every 10 s by the charts in market hours) in a second serial queue -
 *   a `set` and the reads after it waited behind one or two of them. After a change the mode states are read first (the
 *   switches show them), then the condition JSON / status / NXT. ctl:set { quick } (the mode switches) answers right
 *   after the mode states and reads the rest in the background (the value editor keeps waiting for the condition JSON).
 *   Those background reads (conditions / status / get only) run in a third lane, R016Client.bg(), and are dropped once a newer
 *   quick set starts: switches pressed one after another no longer wait ~1.2 s behind the previous change's re-reads.
 *   ctl:unset / ctl:reset take { quick } too. refreshPaper's get also reads the NXT switches (ENABLE_NXT_SESSION / _TRADING):
 *   every switch of the control / settings tabs is shown after that one read (the separate NXT re-read after a change is gone)
 * - [2026-12-01] type=perf - (user 2026-12-01: the collector / other buttons) service settle polls every 1 s (was 2 s); the check
 *   after a start reads every 1 s for up to 5 s and stops at an exit (was one read after a fixed 5 s); deps.forgetGuard drops
 *   the reused other-host check (peer.ts) after a role change here or a failed / refused start
 * - [2026-11-30] type=feat - (user 2026-11-30) the 구성 적용 confirmation says what a 'split' composition is (Select / VWAP /
 *   EdgeAI selections, the 40 tick subscriptions = rule + VWAP)
 * - [2026-11-28] type=feat - A start that ends at once says why (user 2026-11-28: [실행] on a Saturday showed "start 완료 - 현재
 *   active" while r003 had already ended on the closed day): after start / restart the status is read once more 5 s later, and
 *   when r003 is not running and r016 status.last_exit is newer than the status read before the start, "마지막 동작" is the
 *   reason in red (shared lastExitText / exitAfterStart)
 * - [2026-11-23] type=feat - refreshNxt asks for ENABLE_NXT_SESSION and ENABLE_NXT_TRADING in one `get` (a server without the
 *   second key answers rc 2 with the first one - parsed all the same)
 * - [2026-11-05] type=feat - r003 remote control (guide 20261105). R016Client: every server change goes through
 *   `live_trading/r016_control.py` over SSH exec - one serial queue for all calls (never two at once), 30 s timeout (service
 *   verbs 120 s because systemctl waits for r003 to save its state, up to 90 s), stdin for `watchlist set --stdin`, stdout JSON
 *   parsed by shared/control.ts. Controller: status polling every pollSec while connected (coalesced), confirmation dialogs in
 *   the main process (live-order start, stop/restart during market hours, reset, watchlist save), the post-action settle loop
 *   (status every 2 s until the unit leaves activating/deactivating), and a condition reload when the service start time changes
 *   (so "pending" marks clear after a restart). Rejections (rc 2/3) are never retried; an unknown result (timeout / SSH drop) is
 *   resolved by reading `status` again
 * - [2026-11-07] type=feat - NXT session: state.nxt from `get ENABLE_NXT_SESSION` (by the main process right after connect, after set/unset/reset and when
 *   the service start time changes); deps.onNxt lets the main process re-derive the funnel start time
 * - [2026-11-07] type=perf - status polling uses its own interval (settings.statusPollSec, default 30 s; 120 s while the window is
 *   minimized/hidden) instead of the 10 s log poll - each call starts a Python process on the Raspberry Pi
 * - [2026-11-10] type=feat - Local mode: R016Client runs either a shell command over SSH (remote) or argv of a local child process
 *   (R016Client.local, main/localRunner.ts) - same argument checks, same serial queue. The controller takes the client of the
 *   connected host (deps.client), its poll interval (deps.pollMs) and a cross-host guard before start/restart (deps.beforeStart:
 *   the other host must not trade the same account). New channels: ctl:role (get/set primary|standby), ctl:collectorStart,
 *   ctl:jobs / ctl:jobStart / ctl:jobStop / ctl:jobLog (r021 data jobs), ctl:doctor. Saving the watchlist while r003 runs offers
 *   an immediate restart so the new list is watched right away
 * - [2026-11-10] type=fix - Codex review: a service verb pins its client (host) for the whole operation and passes it to the guard;
 *   clear() bumps a connection generation so status / NXT answers of the previous host are dropped; busy() lets the connect refuse
 *   a run-mode switch while a verb runs
 * - [2026-11-11] type=feat - ctl:jobStart keepWatchlist -> r021 --keep-watchlist (scan builds the picks files only, r004 stays);
 *   while r003 runs, a scan / postclose that WOULD rewrite r004 asks first (one dialog together with the KIS-load note)
 * - [2026-11-16] type=feat - 수집기 tab: ctl:collectorDetail / ctl:collectorStop / ctl:collectorExtra / ctl:collectorPrune (r016 collector
 *   detail / stop / extra / prune)
 * - [2026-11-11] type=fix - Tick collector resubscribe: g011 takes the watchlist only when it starts, so codes added later had no
 *   tick files (_009 ABSTAIN_NO_FILE, empty tick chart). ctl:watchlistSet restarts g011 (r016 `collector restart`, which now
 *   respawns it) when status.collector.missing is not empty; new ctl:collectorRestart for the control tab button
 * - [2026-11-11] type=feat - askConfirm(): confirmations are drawn by the renderer (ConfirmDialog) in the app's style instead of the
 *   native message box; confirmBox() keeps its signature on top of it. The r003 start/restart/stop question is a card: LIVE / 장중
 *   tag, "실주문 모드로 실행할까요?", one-line reason and rows 모드 / 프로파일 / 실행 위치 (host label + hostname)
 * - [2026-11-11] type=feat - ctl:jobData (r016 `job data --date D`: collected data + g002 picks of a date, r004 comparison) and
 *   ctl:picksApply (`watchlist apply --date D` after a confirmation; same g011 restart / r003 restart offer as ctl:watchlistSet,
 *   now shared in afterWatchlistWrite) - the data jobs tab runs g002 alone on a collected date and applies the picks afterwards
 * - [2026-11-11] type=refactor - ctl:jobStart takes the pipeline steps (collect / scan / apply -> r021 --no-*) instead of
 *   keepWatchlist; the r003-running note names ③ r004 반영. ctl:picksApply removed - r004 is written by the job's apply step
 * - [2026-11-17] type=feat - ctl:jobDates (r016 `job dates`): the saved date folders for the pipeline card's calendar marks
 * - [2026-11-19] type=fix - r003-running confirm notes use the jobs-tab step names (① 데이터 수집(g001), ③ 감시목록 반영(r004))
 * - [2026-12-05] type=feat - ctl:jobMissing (r016 `job missing --since A --date B`) and ctl:jobStart since / days (-> --since / --days) for the
 *   backfill job (미수집일 수집); the r003-running confirm warns about its KIS calls too
 */

import { METHOD_TARGET_KEYS, parseMethodTargets, VRM_TARGET_KEY, type TargetsDoc } from '../shared/methodUnits';
import { botRunningOf, TRADE_STRATEGY_KO } from '../shared/strategy';
import { dialog, ipcMain, type BrowserWindow } from 'electron';
import { parseVrm, VRM_ALL_KEYS } from '../shared/vrm';
import { ALL_BASIS_KEYS, parseBarBasis } from '../shared/barBasis';
import { ALL_STOP_KEYS, parseStopLoss } from '../shared/stopLoss';
import { EDGE_PLAN_KEYS, parseEdgePlan } from '../shared/edgePlan';
import { RULE_VARIANT_KEY, parseRuleVariant, RULE_PAPER_MODE_KEY, parseRulePaperMode, VWAP_MODE_KEY, VWAP_EXIT_KEYS, parseVwapMode, parseVwapExit, VWAP_LIVE_KEY, VWAP_LIVE_LIMIT_KEYS, parseVwapLive, parseVwapLiveLimits, VWAP_REBOUND_KEY, parseVwapRebound, AUTO_SELL_KEY, AUTO_SELL_SCOPE_KEY, PAPER_KEY, STRATEGY_KEY, parseAutoSell, parseAutoSellScope, parseModes, parsePaperLogOnly, PAPER_LOG_ONLY_KEY, RULE_BUY_KEY, parseRuleBuy, EDGE_LIVE_KEY, EDGE_LIVE_LIMIT_KEYS, parseEdgeLive, parseEdgeLiveLimits, RULE_EXIT_KEYS, parseRuleExit, EDGE_EXIT_KEYS, parseEdgeExit, ALL_ADAPTIVE_EXIT_KEYS, parseAdaptiveExit, ALL_STRATEGY_LIMIT_KEYS, parseStrategyLimits, ALL_STRATEGY_SELL_KEYS, parseStrategySell, EXIT_WHEN_OFF_KEYS, parseExitWhenOff, DAY_CLOSE_KEY, parseDayClose, OFF_HOLDS_KEY, parseOffHolds } from '../shared/paper';
import type { ArgvRunner } from './localRunner';
import type { ConfirmRequest, ConfirmRow, ConfirmSpec } from '../shared/types';
import {
  argProblem,
  buildR016Command,
  isMarketHours,
  kstNowIso,
  knownStopped,
  startOutcome,
  stopOutcome,
  NXT_KEY,
  NXT_ALL_KEYS,
  parseNxt,
  parseR016Output,
  setArgs,
  watchlistStdin,
  checkWatchRows,
  JOB_NAMES,
  type ControlState,
  type DoctorReport,
  type HistoryRow,
  type HoldingsDoc,
  type JobDataInfo,
  type JobDatesInfo,
  type JobList,
  type JobMissingInfo,
  type JobLog,
  type JobStartOpts,
  type NxtState,
  type R016Result,
  type R016Status,
  type RiskProfile,
  type RoleInfo,
  type SchemaDoc,
  type ServiceResult,
  type SetResult,
  type WatchEntry,
  type WatchlistDoc,
  type WatchlistSetResult,
  type CollectorDetail,
  type CollectorPrune,
  type TickExtra,
  validTickCode,
  exitAfterStart,
  lastExitText,
} from '../shared/control';

/** fromCall [2026-12-13]: the limit counts from the call (reads with a deadline only - see SshConnection.exec) */
export type ExecFn = (cmd: string, timeoutMs: number, stdin?: string, fromCall?: boolean) => Promise<{ out: string; err: string; code: number | null }>;

export const R016_TIMEOUT = 30000;
export const R016_SERVICE_TIMEOUT = 120000;
export const R016_CONDITIONS_TIMEOUT = 90000;
/** job start waits for the runner lock (10 s); job stop for the current step to end (up to ~25 s) */
export const R016_JOB_TIMEOUT = 60000;

export interface R016Config {
  remoteRoot: string;
  pythonPath: string;
  by: string;
}

/**
 * Serial queue around r016_control.py: remote = one shell command over ssh exec (`exec`), local = argv of a child process
 * (`argv`, main/localRunner.ts). Arguments are checked the same way for both.
 */
/** [2026-12-01] (user 2026-12-01: a 매매 방식 switch took ~20 s to apply) market-data reads - read-only, no stored state, but a KIS
 *  call each (1.5 ~ 10 s; the charts ask every 10 s in market hours) - run in a queue of their own, so a setting change and the
 *  reads after it never wait behind them */
const DATA_LANE_CMDS = new Set(['bars', 'quote', 'chart-context']);
/** [2026-12-29] tick hole filling for charts (up to ~25 s of KIS calls a run): a queue of its own */
const FILL_LANE_CMD = 'tickfill';
/** [2026-12-13] (connection pinning) r016 calls that change nothing on the host - every other call is pinned to its connection */
const READ_CMDS = new Set(['status', 'schema', 'get', 'history', 'conditions', 'doctor', 'holdings', 'indicators', 'bars', 'quote', 'chart-context']);
const READ_ACTIONS: Record<string, Set<string>> = {
  watchlist: new Set(['get']),
  targets: new Set(['get', 'history']),
  collector: new Set(['status', 'detail']),
  role: new Set(['get']),
  job: new Set(['list', 'log', 'data', 'dates', 'missing']),
};
export function isR016Read(args: string[]): boolean {
  if (READ_CMDS.has(args[0])) return true;
  // (Codex 32nd re-review) `collector extra` without --set and `collector prune` without --apply only read
  if (args[0] === 'collector' && args[1] === 'extra') return !args.includes('--set');
  if (args[0] === 'collector' && args[1] === 'prune') return !args.includes('--apply');
  const acts = READ_ACTIONS[args[0]];
  return !!acts && acts.has(args[1]);
}
/** [2026-12-13] the refusal of a call whose connection changed while it waited (nothing was sent) */
export const SESSION_CHANGED = '연결이 바뀌어 보내지 않았습니다.';
/** [2026-12-01] the only commands the background lane takes (read-only); any other stays in the control lane */
const BG_LANE_CMDS = new Set(['conditions', 'status', 'get']);

export interface R016RunOpts {
  timeoutMs?: number;
  stdin?: string;
  guard?: () => string | null;
  /** [2026-12-01] 'bg' = the background lane (read-only re-reads only) */
  lane?: 'bg';
  /** [2026-12-13] (Codex 21st re-review) epoch ms: past it when the call leaves the queue -> not run; the timeout ends at it */
  deadline?: number;
  /** [2026-12-13] (connection pinning) the connection (sessionId()) the caller decided on - another one when the call leaves the
   *  queue = not sent. Default for a non-read call except the r003 stop: the connection at the call (the stop is always sent -
   *  the emergency stop must not end at a reconnect) */
  pin?: string;
}
/** a client whose calls all go to one lane (fetchConditions takes this or the client itself) */
export interface R016Runner {
  run<T = unknown>(args: string[], opts?: R016RunOpts): Promise<R016Result<T>>;
}

export class R016Client {
  private tail: Promise<unknown> = Promise.resolve();
  private queued = 0;
  /** [2026-12-01] the market-data lane (DATA_LANE_CMDS): serial among themselves, beside the control lane */
  private dataTail: Promise<unknown> = Promise.resolve();
  /** [2026-12-01] the background lane (opts.lane 'bg'): read-only re-reads after a quick set - the next set never waits behind
   *  them (r016 writes go through its lock + temp file + os.replace, so a read beside a write sees the old or the new file) */
  private bgTail: Promise<unknown> = Promise.resolve();
  private fillTail: Promise<unknown> = Promise.resolve();
  /** stderr lines of every call (kept for diagnostics, never parsed) */
  readonly stderrLog: string[] = [];
  /** [2026-12-13] (connection pinning) the connection identity, set by the app (SSH session number + target / local paths);
   *  unset = one fixed connection (tests) */
  session: (() => string) | null = null;

  /** [2026-12-13] the connection a call made now goes over ('' when no identity is set) */
  /** [2026-12-13] (Codex 39th re-review) where commands run, without the connection number (same paths / target after a
   *  reconnect = same place): for remembering what was already done there, never for pinning */
  place: (() => string) | null = null;
  /** [2026-12-14] (Codex 41st re-review) a text = the open connection may not take a change now (SSH settings saved while
   *  connected: the link still goes to the old host) - every pinned call is refused with it; reads and stop still go */
  writeBlock: (() => string | null) | null = null;
  placeId(): string {
    return this.place ? this.place() : this.sessionId();
  }
  sessionId(): string {
    return this.session ? this.session() : '';
  }

  constructor(
    private exec: ExecFn | null,
    private cfg: () => R016Config,
    private argv: ArgvRunner | null = null,
  ) {}

  /** local client: argv runner, no shell */
  static local(runner: ArgvRunner): R016Client {
    return new R016Client(null, () => ({ remoteRoot: '', pythonPath: '', by: '' }), runner);
  }

  /** control-lane calls queued or running (market-data reads do not count) */
  get busy(): boolean {
    return this.queued > 0;
  }

  /** [2026-12-01] this client with every call in the background lane (read-only re-reads only) */
  bg(): R016Runner {
    return { run: <T = unknown>(args: string[], opts: R016RunOpts = {}) => this.run<T>(args, { ...opts, lane: 'bg' }) };
  }

  command(args: string[]): string {
    const c = this.cfg();
    return buildR016Command(c.remoteRoot, c.pythonPath, c.by, args);
  }

  /** opts.guard [2026-11-27, Codex review]: checked in the same tick the command is handed to the SSH session / the local
   *  process, i.e. after it waited in the queue: a returned text refuses the call (nothing is run) - a confirmed write is thus
   *  bound to the connection it was confirmed on */
  run<T = unknown>(args: string[], opts: R016RunOpts = {}): Promise<R016Result<T>> {
    let call: (timeoutMs: number, stdin?: string, fromCall?: boolean) => Promise<{ out: string; err: string; code: number | null }>;
    try {
      if (this.argv) {
        for (const a of args) {
          const p = argProblem(a);
          if (p) throw new Error(p);
        }
        const runner = this.argv;
        call = (t, s) => runner(args, t, s);
      } else {
        const cmd = this.command(args);
        const exec = this.exec!;
        call = (t, s, fc) => exec(cmd, t, s, fc);
      }
    } catch (e) {
      return Promise.resolve({ ok: false, rc: null, data: null, stderr: '', error: (e as Error).message });
    }
    const data = DATA_LANE_CMDS.has(args[0]);
    // (connection pinning) a call that changes something goes only over the connection it was decided on
    const pin = opts.pin ?? (isR016Read(args) || args[0] === 'stop' ? undefined : this.sessionId());
    const work = async () => {
      if (pin !== undefined && this.sessionId() !== pin) return { ok: false, rc: null, data: null, stderr: '', error: SESSION_CHANGED } as R016Result<T>;
      const blocked = pin !== undefined && this.writeBlock ? this.writeBlock() : null;
      if (blocked) return { ok: false, rc: null, data: null, stderr: '', error: blocked } as R016Result<T>;
      const refused = opts.guard ? opts.guard() : null;
      if (refused) return { ok: false, rc: null, data: null, stderr: '', error: refused } as R016Result<T>;
      let timeout = opts.timeoutMs ?? R016_TIMEOUT;
      if (opts.deadline !== undefined) {
        const rest = opts.deadline - Date.now();
        if (rest <= 0) return { ok: false, rc: null, data: null, stderr: '', error: '기한이 지나 실행하지 않았습니다.' } as R016Result<T>;
        timeout = Math.min(timeout, rest);
      }
      const r = await call(timeout, opts.stdin, opts.deadline !== undefined);
      if (r.err.trim()) {
        this.stderrLog.push(`[${new Date().toISOString()}] ${args[0]}: ${r.err.trim().slice(0, 2000)}`);
        if (this.stderrLog.length > 50) this.stderrLog.shift();
      }
      return parseR016Output<T>(r.out, r.err, r.code);
    };
    if (data) {
      const done = this.dataTail.then(work);
      this.dataTail = done.catch(() => undefined);
      return done;
    }
    if (args[0] === FILL_LANE_CMD) {
      const done = this.fillTail.then(work);
      this.fillTail = done.catch(() => undefined);
      return done;
    }
    if (opts.lane === 'bg' && BG_LANE_CMDS.has(args[0])) {
      const done = this.bgTail.then(work);
      this.bgTail = done.catch(() => undefined);
      return done;
    }
    this.queued++;
    const done = this.tail.then(work).finally(() => this.queued--);
    this.tail = done.catch(() => undefined);
    return done;
  }
}

// ---- controller ------------------------------------------------------------------------------

export interface ControlDeps {
  /** r016 client of the host the app is connected to (remote Raspberry Pi or this PC) */
  client: () => R016Client;
  isConnected: () => boolean;
  /** [2026-11-27] what the connection points at now (run mode + SSH host / port / user / remote root, or the local root): a
   *  confirmed write is refused when it changed in between (an automatic reconnect uses the newest settings) */
  hostId?: () => string;
  /** status poll interval in ms (run mode / window visibility) */
  pollMs: () => number;
  /** "라즈베리파이" / "이 PC" - used in messages */
  hostLabel: () => string;
  send: (ch: string, data: unknown) => void;
  win: () => BrowserWindow | null;
  /** reload the condition JSON (values_meta) - called after set/unset/reset and when the service start time changes */
  reloadConditions: (bg?: boolean) => Promise<unknown>;
  /** the server NXT setting was read and changed (or read for the first time) */
  onNxt?: (nxt: NxtState) => void;
  /** every successful status (keep-awake, scheduler) */
  onStatus?: (s: R016Status) => void;
  /**
   * Before start/restart: make sure the other host does not trade this account (its r003 stopped, its role standby, this
   * host primary). Returns an error to refuse, or cancelled when the user declined a confirmation.
   */
  /** guard [2026-12-13]: refuses a write when the connection changed since the start was decided (R016RunOpts.guard) */
  /** peerGuard [2026-12-13] (Codex 32nd re-review): a refusal once the other host's connection the check was about changed - asked
   *  again when the start command leaves the queue */
  beforeStart?: (verb: ServiceVerb, client: R016Client, guard?: () => string | null) => Promise<{ ok: boolean; error?: string; cancelled?: boolean; peerGuard?: () => string | null }>;
  /** [2026-12-01] drop a reused beforeStart pass (a role changed here, or a start after it failed) */
  forgetGuard?: () => void;
}

const errMsg = (e: unknown) => String((e as Error)?.message || e).split('\n')[0];
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

export type ServiceVerb = 'start' | 'stop' | 'restart';
export interface ServiceOpts {
  dryRun?: boolean;
  profile?: RiskProfile;
}
export interface OpResult<T = unknown> {
  ok: boolean;
  error?: string;
  cancelled?: boolean;
  data?: T | null;
}

/**
 * [2026-11-11] Confirmations are shown by the renderer in the app's own style (components/ConfirmDialog): 'confirm:ask' carries the
 * ConfirmSpec + id, 'confirm:answer' brings the answer back. A closed window answers "no". Electron's native message box is used
 * only when there is no window to draw in (or it is still loading).
 */
const pendingConfirms = new Map<number, (ok: boolean) => void>();
let confirmSeq = 0;
let confirmIpcReady = false;
export async function askConfirm(win: BrowserWindow | null, spec: ConfirmSpec): Promise<boolean> {
  if (!win || win.isDestroyed() || win.webContents.isLoading()) {
    const detail = [spec.message, ...(spec.rows || []).map((r) => `${r.k}: ${r.v}`)].filter(Boolean).join('\n');
    const opts = { type: 'warning' as const, title: spec.kicker, message: spec.title, detail, buttons: [spec.okLabel, spec.cancelLabel || '취소'], defaultId: 1, cancelId: 1, noLink: true };
    const r = win && !win.isDestroyed() ? await dialog.showMessageBox(win, opts) : await dialog.showMessageBox(opts);
    return r.response === 0;
  }
  if (!confirmIpcReady) {
    confirmIpcReady = true;
    ipcMain.on('confirm:answer', (_e, id: number, ok: boolean) => {
      const done = pendingConfirms.get(id);
      if (done) done(!!ok);
    });
  }
  const id = ++confirmSeq;
  return new Promise<boolean>((resolve) => {
    const onClosed = () => done(false);
    const done = (ok: boolean) => {
      if (!pendingConfirms.delete(id)) return;
      win.removeListener('closed', onClosed);
      resolve(ok);
    };
    pendingConfirms.set(id, done);
    win.once('closed', onClosed);
    if (win.isMinimized()) win.restore();
    win.focus();
    win.webContents.send('confirm:ask', { id, ...spec } as ConfirmRequest);
  });
}

/** title = kicker line, message = the question, detail = the line under it (kept for the older call sites) */
export function confirmBox(win: BrowserWindow | null, title: string, message: string, detail: string, okLabel: string): Promise<boolean> {
  return askConfirm(win, { kicker: title, title: message, message: detail, okLabel });
}

export function createControl(deps: ControlDeps) {
  const cl = () => deps.client();
  let state: ControlState = { status: null, busy: null };
  let timer: NodeJS.Timeout | null = null;
  let statusInFlight: Promise<R016Status | null> | null = null;
  /** [2026-12-13] status reads in the order they started: an answer older than the one shown is not applied (Codex 20th re-review) */
  let statusSeq = 0;
  let statusShown = 0;
  /** [2026-12-13] the read whose error is shown last (service() tells its own read's failure from an older one) */
  let errSeq = 0;
  /** [2026-12-13] (Codex 28th re-review) the read whose successful status is applied last, and its connection */
  let lastOkSeq = 0;
  let lastOkHost = '';
  /** [2026-12-13] (Codex 27th re-review) a forced read's own failure, by its number (ownRead takes it; the newest 20 kept) */
  const readErrors = new Map<number, string>();
  const keepReadError = (seq: number, msg: string) => {
    readErrors.set(seq, msg);
    if (readErrors.size > 20) readErrors.delete(readErrors.keys().next().value as number);
  };
  /** connection generation: bumped by clear() (disconnect / run-mode switch) - answers of an older generation are dropped */
  let gen = 0;

  const push = (patch: Partial<ControlState>) => {
    state = { ...state, ...patch };
    deps.send('control', state);
  };

  const confirm = (title: string, message: string, detail: string, okLabel: string) => confirmBox(deps.win(), title, message, detail, okLabel);
  const notConnected = () => `${deps.hostLabel()}에 연결되어 있지 않습니다.`;

  /** `status` (coalesced: concurrent callers share one call). force [2026-12-13]: a call of its own, started now (the reads after a
   *  service verb must not take or wait for one started before it) */
  function refreshStatus(bg = false, force = false, deadline?: number): Promise<R016Status | null> {
    if (statusInFlight && !force) return statusInFlight;
    const myGen = gen;
    const mySeq = ++statusSeq;
    // (connection pinning) an answer is applied only on the connection its read started on (a reconnect in between = not applied)
    const myHost = deps.hostId?.() ?? '';
    const p: Promise<R016Status | null> = (async () => {
      if (!deps.isConnected()) {
        push({ error: notConnected() });
        return null;
      }
      try {
        const r = await (bg ? cl().bg() : cl()).run<R016Status>(['status'], deadline !== undefined ? { deadline } : {});
        if (myGen !== gen) return null; // asked before a disconnect / host switch: the answer is about the old host
        if ((deps.hostId?.() ?? '') !== myHost) {
          // (connection pinning) answered over a connection that is gone: not applied; a forced read gives that as its reason
          if (force && !(deadline !== undefined && Date.now() >= deadline)) keepReadError(mySeq, '연결이 바뀌어 상태 응답을 쓰지 않았습니다.');
          return null;
        }
        if (!r.ok || !r.data) {
          // (Codex 21st re-review) a read that ran out of its caller's time is the caller's to report; a shown error counts in the
          // read order (an older success arriving later does not clear it)
          if (deadline !== undefined && Date.now() >= deadline) return null;
          if (force) keepReadError(mySeq, r.error || 'status 실패');
          if (mySeq >= statusShown) {
            statusShown = mySeq;
            errSeq = mySeq;
            push({ error: r.error || 'status 실패' });
          }
          return null;
        }
        const prev = state.status;
        const s = r.data;
        // (Codex 22nd re-review) past its caller's deadline the caller has reported "not known" already: not applied either
        if (deadline !== undefined && Date.now() >= deadline) return null;
        if (mySeq < statusShown) return s; // a newer read was shown already: this older answer is not applied
        statusShown = mySeq;
        lastOkSeq = mySeq;
        lastOkHost = myHost;
        push({ status: s, statusAt: Date.now(), error: undefined });
        deps.onStatus?.(s);
        // service (re)started or stopped since the last status -> pending marks in the condition JSON changed
        // [2026-12-01] (user 2026-12-01: every 매매 방식 card "확인 불가" while r003 ran) also when r003's own snapshot changes: the
        // service starts first, r003 writes its snapshot ~20-30 s later (login, market-day check) - a refresh at the service start
        // read every "running" value as null and nothing asked again
        const snapKey = (x: R016Status | null) => `${x?.snapshot?.pid ?? ''}|${x?.snapshot?.started_at ?? ''}|${x?.applied_state_known ?? ''}`;
        if (
          prev &&
          (prev.service?.started_at !== s.service?.started_at ||
            (prev.service?.active_state === 'active') !== (s.service?.active_state === 'active') ||
            snapKey(prev) !== snapKey(s))
        ) {
          void deps.reloadConditions();
          // [2026-12-01] NXT is read by refreshPaper below (one get - was a separate refreshNxt)
          // [2026-11-26] + the mode states (paper / strategy / Edge live ...): their "running" side changes with the service too -
          // a start by the scheduler or the other app left "봇이 실행 중이 아닙니다" in the paper window
          void refreshPaper();
        }
        return s;
      } catch (e) {
        if (force && !(deadline !== undefined && Date.now() >= deadline)) keepReadError(mySeq, errMsg(e));
        if (myGen === gen && mySeq >= statusShown && !(deadline !== undefined && Date.now() >= deadline)) {
          statusShown = mySeq;
          errSeq = mySeq;
          push({ error: errMsg(e) });
        }
        return null;
      }
    })().finally(() => {
      if (statusInFlight === p) statusInFlight = null;
    });
    // (Codex 22nd re-review) a forced read is the verb's own (bounded by its deadline): nobody joins it
    if (!force) statusInFlight = p;
    return p;
  }

  /** ENABLE_NXT_SESSION (base / override / running). Failures keep the last known value. */
  /** [2026-12-01] answers are applied in the order the reads started (a background read may end after a newer one) */
  let nxtSeq = 0;
  let nxtApplied = 0;
  async function refreshNxt(bg = false): Promise<NxtState | undefined> {
    if (!deps.isConnected()) return state.nxt;
    const myGen = gen;
    const mySeq = ++nxtSeq;
    const c = bg ? cl().bg() : cl();
    try {
      // [2026-11-23] + ENABLE_NXT_TRADING. An older server reports it as unknown (rc 2) but still returns the first key
      // [2026-12-04 Codex] a server without the method keys answers rc 2 with the keys it knows: those are used as they are
      const r = await c.run(['get', ...NXT_ALL_KEYS]); // [2026-12-09] + 프리 / 정규장 keys
      let parsed = parseNxt(r.data);
      if (!parsed) {
        const r2 = await c.run(['get', NXT_KEY]);
        parsed = r2.ok ? parseNxt(r2.data) : null;
      }
      if (myGen !== gen) return state.nxt;
      return applyNxt(mySeq, parsed);
    } catch {
      return state.nxt;
    }
  }
  /** an NXT answer (refreshNxt, or refreshPaper's combined get) started as read `seq` - older than one applied already: dropped */
  function applyNxt(seq: number, nxt: NxtState | null): NxtState | undefined {
    if (!nxt || seq < nxtApplied) return state.nxt;
    nxtApplied = seq;
    const prev = state.nxt;
    push({ nxt });
    if (!prev || JSON.stringify(prev) !== JSON.stringify(nxt)) deps.onNxt?.(nxt);
    return nxt;
  }

  function startPolling(): void {
    stopPolling();
    const loop = () => {
      timer = setTimeout(async () => {
        // skip a poll while a write is queued - the action itself refreshes the status afterwards
        if (deps.isConnected() && !state.busy && !cl().busy) await refreshStatus();
        if (timer) loop();
      }, deps.pollMs());
    };
    loop();
    void refreshStatus();
  }

  function stopPolling(): void {
    if (timer) clearTimeout(timer);
    timer = null;
  }

  /** After a service verb: status every SETTLE_POLL_MS until the unit settles (stop: up to 100 s, start/restart: 40 s). */
  /** [2026-11-28] after a start the status is read once more this much later (r003 ends within ~2 s when it will not trade) */
  const START_CONFIRM_MS = 5000;
  /** [2026-12-01] (user 2026-12-01: every button's wait) was 2 s - a settled unit is seen up to a second sooner */
  const SETTLE_POLL_MS = 1000;

  /** [2026-12-13] (Codex 19th / 20th re-review) a status read of its own started now - one already in flight (a poll / a background
   *  reload started before the verb, maybe queued behind other background reads) describes the bot before the verb and is neither
   *  used nor waited for; the read is bounded by ms (queue wait included): null past it */
  function freshStatus(ms: number): Promise<R016Status | null> {
    const wait = Math.max(0, ms);
    // (Codex 21st re-review) the read itself ends at the deadline too (R016RunOpts.deadline), and past it no later caller joins it
    const mySeq = statusSeq + 1; // the number refreshStatus gives the read started on the next line
    const myHost = deps.hostId?.() ?? '';
    const p = refreshStatus(false, true, Date.now() + wait);
    // (Codex 28th re-review) a newer successful status applied meanwhile is the latest word over this read's own (older) answer -
    // (connection pinning) only one of the same connection
    const latest = (s: R016Status | null) => (lastOkSeq > mySeq && lastOkHost === myHost && (deps.hostId?.() ?? '') === myHost && state.status ? state.status : s);
    return new Promise((resolve) => {
      const t = setTimeout(() => resolve(latest(null)), wait);
      void p.then((s) => {
        clearTimeout(t);
        resolve(latest(s));
      });
    });
  }

  /** [2026-12-13] (Codex 26th / 27th re-review) a read of its own for a decision before a verb: a newer status shown meanwhile is the
   *  latest word (an older answer of this read is not proof alone); a failure is this read's own (its error, or no answer in ms -
   *  shown when nothing newer is) */
  async function ownRead(ms: number): Promise<{ s: R016Status | null; err?: string }> {
    const seq = statusSeq + 1; // the number refreshStatus gives the read freshStatus starts now
    const g = gen;
    const s = await freshStatus(ms);
    const own = readErrors.get(seq);
    readErrors.delete(seq);
    if (g !== gen) return { s: null, err: '연결이 바뀌었습니다.' };
    if (s) return { s }; // freshStatus already took a newer successful status (lastOkSeq)
    const err = own ?? `상태 조회 응답이 없습니다 (${ms / 1000}초).`;
    if (!own && statusShown < seq) {
      statusShown = seq;
      errSeq = seq;
      push({ error: err });
    }
    return { s: null, err };
  }

  async function settle(verb: ServiceVerb): Promise<R016Status | null> {
    const limit = Date.now() + (verb === 'stop' ? 100000 : 40000);
    let s = await freshStatus(limit - Date.now());
    while (Date.now() < limit) {
      const st = s?.service?.active_state;
      const transitional = st === 'activating' || st === 'deactivating' || s?.service?.sub_state === 'auto-restart';
      if (s && !transitional && (verb !== 'stop' || st !== 'active')) break;
      await sleep(SETTLE_POLL_MS);
      if (!deps.isConnected() || Date.now() >= limit) break;
      s = await freshStatus(limit - Date.now());
    }
    return s;
  }

  /** requireRunning [2026-12-01]: a restart only of an r003 that runs right now (read inside the busy section) - never a start */
  /** pin [2026-12-13] (Codex 28th re-review): the connection the caller decided on (the watch-list restart: where the list was
   *  written) - another one now = notKnown, nothing sent */
  async function service(verb: ServiceVerb, opts: ServiceOpts, skipConfirm = false, requireRunning = false, pin?: { gen: number; host: string; sid?: string }): Promise<OpResult<ServiceResult> & { notRunning?: boolean; notKnown?: boolean; stopUnconfirmed?: boolean; startUnconfirmed?: boolean; exitedAfterStart?: string }> {
    if (state.busy) return { ok: false, error: `다른 작업(${state.busy}) 진행 중입니다.` };
    if (!deps.isConnected()) return { ok: false, error: notConnected() };
    // the host this operation acts on, fixed for its whole duration (connect refuses to switch the run mode while busy)
    const client = cl();
    const myGen = gen;
    // (Codex 26th re-review) the same connection throughout: a reconnect (hostId counts SSH sessions) or a host switch in between
    // makes the reads after the verb no proof of what it did
    const myHost = deps.hostId?.() ?? '';
    const same = () => myGen === gen && deps.isConnected() && (deps.hostId?.() ?? '') === myHost;
    if (pin && (pin.gen !== myGen || pin.host !== myHost)) return { ok: false, notKnown: true, error: '연결이 바뀌어 재시작하지 않았습니다.' };
    const sendGuard = () => (same() ? null : '연결이 바뀌어 취소했습니다 (명령 안 보냄).');
    // (connection pinning) a start / restart goes only over the connection decided on (the caller's, else the one at this call)
    const sid = pin?.sid ?? client.sessionId();
    push({ busy: verb });
    try {
      // (Codex 25th re-review) a read of its own, never one started before (a poll / background read from before the dialog of the
      // watch-list restart could say running for a bot stopped since)
      // (Codex 26th / 27th re-review) this read's own failure is the reason (not an older error on screen, not a later read's)
      const { s: cur, err: readErr } = await ownRead(R016_TIMEOUT);
      // (Codex 17th re-review) a restart that needs a running bot and cannot read the status: not known (not "not running")
      if (requireRunning && !cur) return { ok: false, notKnown: true, error: readErr || '현재 상태를 읽지 못해 재시작하지 않았습니다.' };
      // (Codex 16th re-review) a stop is still sent when the status cannot be read (the emergency stop must not stop at a read error)
      if (!cur && verb !== 'stop') return { ok: false, error: readErr || '현재 상태를 읽지 못했습니다.' };
      // (Codex 16th re-review) only the fresh status proves a run here: the stored running values may be a stopped run's
      if (requireRunning) {
        const run = botRunningOf({ status: cur });
        if (run === false) return { ok: false, notRunning: true, error: 'r003 이 실행 중이 아니라 재시작하지 않았습니다.' };
        if (run === null) return { ok: false, notKnown: true, error: 'r003 실행 여부를 확인하지 못해 재시작하지 않았습니다.' };
      }
      if (verb === 'start' && cur?.external_r003?.length) {
        return {
          ok: false,
          error:
            cur?.host?.platform === 'windows'
              ? '이 PC에서 감시 프로세스 밖으로 실행된 r003이 있습니다 (콘솔 등). [정지]로 먼저 끝낸 뒤 실행하세요.'
              : '서비스 밖(screen/터미널)에서 r003이 실행 중입니다. 서버의 screen 세션에서 r003을 종료한 뒤 앱에서 실행하세요.',
        };
      }
      const args: string[] = [verb];
      if (verb !== 'stop') {
        // flags only when they change the stored env (r003.env); none = keep the previous settings
        if (opts.dryRun !== undefined && opts.dryRun !== cur?.dry_run) args.push(opts.dryRun ? '--dry-run' : '--live');
        if (opts.profile && opts.profile !== cur?.risk_profile) args.push('--profile', opts.profile);
      }
      const dryRun = opts.dryRun ?? cur?.dry_run;
      const live = verb !== 'stop' && !dryRun; // real orders
      const market = verb !== 'start' && isMarketHours(cur?.generated_at ?? kstNowIso()); // sell evaluation pauses while stopped
      // (Codex 18th re-review) a bot known stopped: no market-hours question (nothing pauses), the stop is still sent
      const alreadyStopped = verb === 'stop' && knownStopped(cur);
      if ((live || market) && !skipConfirm && !alreadyStopped) {
        const label = verb === 'start' ? '실행' : verb === 'stop' ? '정지' : '재시작';
        const prof = opts.profile || cur?.risk_profile;
        const where = `${deps.hostLabel()}${cur?.host?.hostname ? ` · ${cur.host.hostname}` : ''}`;
        const rows: ConfirmRow[] = [];
        if (verb !== 'stop') {
          rows.push({ k: '모드', v: dryRun ? 'dry-run (주문 안 냄)' : '실주문 (dry-run 꺼짐)', tone: live ? 'live' : undefined }, { k: '프로파일', v: String(prof || '-') });
        }
        rows.push({ k: '실행 위치', v: where });
        const pause = verb === 'stop' ? '정지된 동안' : '재시작되는 동안';
        const spec: ConfirmSpec = live
          ? {
              tag: 'LIVE',
              tagTone: 'live',
              kicker: `r003 ${label}`,
              title: `실주문 모드로 ${label}할까요?`,
              message: `r003이 ${deps.hostLabel()}에서 실제 매수·매도 주문을 전송합니다.${market ? ` 장중이라 ${pause} 보유 종목의 매도 조건 평가가 멈춥니다.` : ''}`,
              rows,
              okLabel: `실주문으로 ${label}`,
            }
          : {
              tag: '장중',
              tagTone: 'warn',
              kicker: `r003 ${label}`,
              title: `장중에 ${label}할까요?`,
              message: `${pause} 보유 종목의 매도 조건 평가가 중단됩니다.`,
              rows,
              okLabel: label,
            };
        if (!(await askConfirm(deps.win(), spec))) return { ok: false, cancelled: true };
      }
      let peerGuard: (() => string | null) | undefined;
      if (verb !== 'stop' && deps.beforeStart) {
        const g = await deps.beforeStart(verb, client, sendGuard);
        if (!g.ok) return { ok: false, error: g.error, cancelled: g.cancelled };
        peerGuard = g.peerGuard;
      }
      if (myGen !== gen || client !== cl()) return { ok: false, error: '연결이 바뀌어 취소했습니다.' };
      // (Codex 26th re-review) the confirmations / the cross-host guard took time: a restart that requires a running bot reads it
      // once more right before the command (r003 stopped meanwhile is not started again)
      if (requireRunning) {
        // (Codex 27th re-review) a newer status shown while this read answered late is the latest word
        const { s: again, err: againErr } = await ownRead(R016_TIMEOUT);
        const run = again ? botRunningOf({ status: again }) : null;
        if (run === false) return { ok: false, notRunning: true, error: 'r003 이 실행 중이 아니라 재시작하지 않았습니다.' };
        if (run === null) return { ok: false, notKnown: true, error: `r003 실행 여부를 확인하지 못해 재시작하지 않았습니다${againErr ? ` - ${againErr}` : ''}` };
        if (myGen !== gen || client !== cl()) return { ok: false, error: '연결이 바뀌어 취소했습니다.' };
      }
      let r: R016Result<ServiceResult> | null = null;
      let unknown: string | undefined;
      let refused: string | null = null;
      try {
        // (Codex 27th re-review) a start / restart leaves the queue only on the connection its checks ran on (a reconnect in between
        // refuses it - nothing sent); a stop is still sent (the emergency stop must not end at a reconnect)
        r = await client.run<ServiceResult>(args, { timeoutMs: R016_SERVICE_TIMEOUT, ...(verb !== 'stop' ? { guard: () => (refused = sendGuard() ?? peerGuard?.() ?? null), pin: sid } : {}) });
      } catch (e) {
        unknown = errMsg(e);
      }
      // (Codex 28th re-review) refused at the queue (another connection): nothing was sent - say so at once, no settle
      if (!refused && r && !r.ok && r.error === SESSION_CHANGED) refused = `${SESSION_CHANGED} (명령 안 보냄)`;
      if (refused) {
        deps.forgetGuard?.();
        push({ lastAction: { verb, ok: false, message: refused, at: Date.now() } });
        return { ok: false, error: refused };
      }
      let after = await settle(verb);
      // [2026-11-28] r003 ends by itself within seconds on a closed day / empty watchlist / failed login: the unit is still
      // "active" right after systemctl start, so look once more before saying it runs
      // [2026-12-01] read every SETTLE_POLL_MS within START_CONFIRM_MS and stop at an exit (was one read after a fixed 5 s)
      // [2026-12-13] (Codex 21st re-review) startOutcome decides (active, not auto-restart; a transitional state is read again);
      // the last read of this check failing leaves the start unconfirmed (not the earlier "active")
      // (Codex 24th re-review) the settle read answered as the connection dropped / the host switched: not confirmed either
      let lost = verb !== 'stop' && !same();
      if (verb !== 'stop' && !lost && !unknown && r?.ok && startOutcome(after) === 'running') {
        // (Codex 22nd re-review) every read inside the window: a poll every SETTLE_POLL_MS, the last one gets what is left and
        // nothing is read after the window; a disconnect during it = not confirmed
        // (Codex 23rd re-review) the window is observed to its end: the last read starts at it (bounded by SETTLE_POLL_MS more,
        // the hard deadline); no read starts after it; a disconnect / host switch at any read = not confirmed
        const end = Date.now() + START_CONFIRM_MS;
        const hard = end + SETTLE_POLL_MS;
        for (;;) {
          await sleep(Math.min(SETTLE_POLL_MS, Math.max(0, end - Date.now())));
          const now = Date.now(); // (Codex 25th re-review) one clock reading for both
          const last = now >= end;
          // (Codex 24th re-review) a read before the window end ends at it, so a slow read never takes the last read's time
          const rest = (last ? hard : end) - now;
          if (!same() || rest <= 0) {
            lost = true;
            break;
          }
          const s = await freshStatus(rest);
          if (s) after = s;
          lost = !s || !same();
          if (!same()) break;
          if (startOutcome(after) === 'stopped' || exitAfterStart(cur, after, botRunningOf({ status: after }))) break;
          if (last) break;
        }
      }
      void refreshPaper(); // a (re)start applies a stored mode change: running / pending change with it
      const st = after?.service?.active_state || '?';
      // (Codex 16th re-review) the fresh status alone: the stored running values are the previous run's until refreshPaper
      // (Codex 25th re-review) reads that lost the connection / host prove nothing - an exit included: unconfirmed
      const ended = verb !== 'stop' && !lost ? exitAfterStart(cur, after, botRunningOf({ status: after })) : null;
      let res: OpResult<ServiceResult>;
      if (unknown) res = { ok: false, error: `결과를 받지 못했습니다 (${unknown}). 상태를 다시 읽었습니다: ${st}` };
      else if (!r!.ok) res = { ok: false, error: r!.error, data: r!.data };
      else res = { ok: true, data: r!.data };
      // (Codex 18th re-review) the stop command succeeding is not the bot stopping: judge it by the status read after it
      // (Codex 26th re-review) reads on another connection than the stop's are no proof: not known
      const left = verb === 'stop' && res.ok ? (same() ? stopOutcome(after) : 'unknown') : null;
      if (left === 'still_running') {
        const ext = after?.external_r003?.length || 0;
        res = { ok: false, error: `정지 요청은 보냈지만 r003 이 아직 실행 중입니다${ext ? ` (서비스 밖 r003 ${ext}개 - 직접 종료해야 합니다)` : ` (현재 ${st})`}.`, data: res.data };
      }
      // (Codex 20th re-review) a start / restart without a new last_exit is judged by the status too: up -> started, proven
      // stopped (inactive / failed) -> not running, not known -> unconfirmed (the command succeeding is not the bot running)
      const upAfter = verb !== 'stop' && res.ok && !ended ? (lost ? 'unknown' : startOutcome(after)) : null;
      const notUp = upAfter === 'stopped' ? `봇이 실행 중이 아닙니다 (현재 ${st})` : null;
      if (verb !== 'stop' && (!res.ok || ended || notUp)) deps.forgetGuard?.(); // [2026-12-01] check the other host again next time
      const message = !res.ok
        ? res.error || '실패'
        : ended
          ? `${verb} 했지만 봇이 바로 종료했습니다 - ${lastExitText(ended)}`
          : notUp
            ? `${verb} 했지만 ${notUp}`
            : upAfter === 'unknown'
              ? `${verb} 요청 완료 - 상태로 실행을 확인하지 못함 (실행 확인 불가)`
              : left === 'unknown'
            ? 'stop 요청 완료 - 상태로 정지를 확인하지 못함 (정지 확인 불가)'
            : alreadyStopped
              ? `stop 완료 - 요청 때 이미 정지 상태 (현재 ${st})`
              : `${verb} 완료 - 현재 ${st}`;
      push({ lastAction: { verb, ok: res.ok && !ended && !notUp, message, at: Date.now() } });
      if (left === 'unknown') return { ...res, stopUnconfirmed: true };
      // (Codex 19th re-review) the command worked but the bot ended right away: the caller must not report it as running
      if (res.ok && ended) return { ...res, exitedAfterStart: lastExitText(ended) };
      if (notUp) return { ...res, exitedAfterStart: `실행 후 상태 ${st} (실행 중 아님)` };
      if (upAfter === 'unknown') return { ...res, startUnconfirmed: true };
      return res;
    } finally {
      push({ busy: null });
    }
  }

  /** [2026-11-12] EDGE_ONLY_MODE (paper trading on / off, restart pending). A server without the key leaves it undefined. */
  async function refreshPaper(): Promise<void> {
    if (!deps.isConnected()) return;
    const myGen = gen;
    const nxtRead = ++nxtSeq;
    try {
      // [2026-11-25] + the paper exits (EDGE_ONLY_TP_PCT / SL_PCT / HORIZON_MIN); r016 lists unknown keys apart, so an older server still answers
      // [2026-11-25] + Edge AI live orders (EDGE_LIVE_ORDERS and its limits)
      // [2026-12-01] + the NXT switches (user 2026-12-01: the NXT section's change / reset): one get for every switch of the
      // control / settings tabs, so a quick change shows them all after this one read
      const getKeys = Array.from(new Set([...NXT_ALL_KEYS, ...VRM_ALL_KEYS, ...ALL_BASIS_KEYS, ...ALL_STOP_KEYS, ...EDGE_PLAN_KEYS, STRATEGY_KEY, PAPER_KEY, AUTO_SELL_KEY, AUTO_SELL_SCOPE_KEY, PAPER_LOG_ONLY_KEY, RULE_BUY_KEY, RULE_PAPER_MODE_KEY, RULE_VARIANT_KEY, VWAP_MODE_KEY, ...Object.values(VWAP_EXIT_KEYS), VWAP_LIVE_KEY, ...Object.values(VWAP_LIVE_LIMIT_KEYS), VWAP_REBOUND_KEY, EDGE_LIVE_KEY, ...Object.values(EDGE_LIVE_LIMIT_KEYS), ...Object.values(RULE_EXIT_KEYS), ...Object.values(EDGE_EXIT_KEYS), ...ALL_ADAPTIVE_EXIT_KEYS, ...ALL_STRATEGY_LIMIT_KEYS, ...ALL_STRATEGY_SELL_KEYS, ...Object.values(METHOD_TARGET_KEYS), VRM_TARGET_KEY, ...Object.values(EXIT_WHEN_OFF_KEYS), DAY_CLOSE_KEY, OFF_HOLDS_KEY]));
      const r = await cl().run(['get', ...getKeys]);
      if (myGen !== gen) return;
      const m = parseModes(r.data);
      const aRule = parseAdaptiveExit(r.data, 'rule');
      const aEdge = parseAdaptiveExit(r.data, 'edge');
      const aVwap = parseAdaptiveExit(r.data, 'vwap');
      const adaptiveExit = aRule || aEdge || aVwap ? { ...(aRule ? { rule: aRule } : {}), ...(aEdge ? { edge: aEdge } : {}), ...(aVwap ? { vwap: aVwap } : {}) } : undefined;
      push({
        paper: m.paper || undefined,
        strategy: m.strategy || undefined,
        autoSell: parseAutoSell(r.data) || undefined,
        autoSellScope: parseAutoSellScope(r.data) || undefined,
        paperLogOnly: parsePaperLogOnly(r.data) || undefined,
        ruleBuy: parseRuleBuy(r.data) || undefined,
        rulePaperMode: parseRulePaperMode(r.data) || undefined,
        ruleVariant: parseRuleVariant(r.data) || undefined,
        vwapMode: parseVwapMode(r.data) || undefined,
        vwapExit: parseVwapExit(r.data) || undefined,
        vwapLive: parseVwapLive(r.data) || undefined,
        vwapLiveLimits: parseVwapLiveLimits(r.data) || undefined,
        vwapRebound: parseVwapRebound(r.data) || undefined,
        // [2026-12-20] VWAP 회복 모멘텀 card; (Codex card review 2/3) a failed read (no values object) keeps the last state marked
        // stale (the card stays with its unsaved edits but locks: a save may have gone through) - a real answer without the keys
        // (an older server) hides it
        vrm:
          parseVrm(r.data) ||
          (r.data && typeof (r.data as { values?: unknown }).values === 'object' && (r.data as { values?: unknown }).values
            ? undefined
            : state.vrm && { ...state.vrm, stale: true }),
        edgePlan: parseEdgePlan(r.data) || undefined,     // [2026-12-31] learned split exits, both bases
        stopLoss: parseStopLoss(r.data) || undefined,     // [2026-12-30] 손절 on / off per method
        barBasis: parseBarBasis(r.data) || undefined,     // [2026-12-25] (dual-basis step 2)
        edgeLive: parseEdgeLive(r.data) || undefined,
        edgeLiveLimits: parseEdgeLiveLimits(r.data) || undefined,
        ruleExit: parseRuleExit(r.data) || undefined,
        edgeExit: parseEdgeExit(r.data) || undefined,
        adaptiveExit,
        strategyLimits: {
          rule: parseStrategyLimits(r.data, 'rule'),
          edge: parseStrategyLimits(r.data, 'edge'),
          vwap: parseStrategyLimits(r.data, 'vwap'),
        },
        strategySell: {
          rule: parseStrategySell(r.data, 'rule'),
          edge: parseStrategySell(r.data, 'edge'),
          vwap: parseStrategySell(r.data, 'vwap'),
        },
        targets: parseMethodTargets(r.data),
        exitWhenOff: parseExitWhenOff(r.data),
        dayClose: parseDayClose(r.data) || undefined,
        offHolds: parseOffHolds(r.data) || undefined,
      });
      applyNxt(nxtRead, parseNxt(r.data));
    } catch {
      /* keep the last known value; the VWAP 회복 모멘텀 card locks on it (Codex card review 3: a save may have gone through) */
      if (myGen === gen && state.vrm && !state.vrm.stale) push({ vrm: { ...state.vrm, stale: true } });
      // [2026-12-25] (agy step-2 P3) the bar basis rows hide until a read succeeds (no switch from an old value)
      if (myGen === gen && state.barBasis) push({ barBasis: undefined });
      if (myGen === gen && state.stopLoss) push({ stopLoss: undefined });
    }
  }

  /** [2026-12-01] the mode states first: the 매매 방식 / 자동 매도 switches show them (was read last, after the condition JSON) */
  async function afterOverrideChange(): Promise<void> {
    await refreshPaper(); // [2026-12-01] NXT included
    await deps.reloadConditions();
    await refreshStatus();
  }

  // ---- IPC ----
  /** exec errors (timeout, SSH drop) become { ok:false } instead of a rejected invoke */
  const handle = (ch: string, fn: (...a: never[]) => unknown) =>
    ipcMain.handle(ch, async (_e, ...a: unknown[]) => {
      try {
        return await (fn as (...x: unknown[]) => unknown)(...a);
      } catch (e) {
        return { ok: false, error: errMsg(e) };
      }
    });
  const needConn = () => (deps.isConnected() ? null : { ok: false, error: notConnected() });
  ipcMain.handle('ctl:state', () => state);
  ipcMain.handle('ctl:status', async () => {
    await refreshStatus();
    return state;
  });
  handle('ctl:service', (verb: ServiceVerb, opts: ServiceOpts) => {
    if (!['start', 'stop', 'restart'].includes(verb)) return { ok: false, error: `알 수 없는 동작: ${verb}` };
    return service(verb, opts || {});
  });
  handle('ctl:schema', async (all: boolean) => {
    const r = await cl().run<SchemaDoc>(all ? ['schema', '--all'] : ['schema']);
    return { ok: r.ok, error: r.error, data: r.data };
  });
  let quickSeq = 0;
  /** after a quick set / unset: the mode states now (the switches show them); the rest in the background lane - the next change
   *  does not wait behind it (user 2026-12-01: switches pressed one after another) - dropped once a newer quick change started */
  async function quickReload(): Promise<void> {
    await refreshPaper();
    const mine = ++quickSeq;
    void (async () => {
      for (const step of [() => deps.reloadConditions(true), () => refreshStatus(true)]) { // NXT: in refreshPaper's get
        if (mine !== quickSeq) return;
        await step();
      }
    })().catch(() => undefined);
  }
  // [2026-12-01] opts.quick (user 2026-12-01: the ~1.6 s re-read after a 매매 방식 switch): answer once the mode states are read
  // again (all a switch shows); the condition JSON / status / NXT follow in the background and are pushed when read
  handle('ctl:set', async (changes: Record<string, unknown>, opts?: { quick?: boolean }) => {
    const args = setArgs(changes || {});
    if (!args.length) return { ok: true, data: { ok: true, accepted: {}, rejected: {} } };
    const r = await cl().run<SetResult>(['set', ...args]);
    // accepted keys are stored even when others were rejected (rc 2) -> always reload
    if (r.data) await (opts?.quick ? quickReload() : afterOverrideChange());
    return { ok: r.ok, error: r.error, data: r.data };
  });
  // [2026-12-01] { quick } as ctl:set (user 2026-12-01: 기본값 되돌리기 took ~1.7 s too)
  handle('ctl:unset', async (keys: string[], opts?: { quick?: boolean }) => {
    if (!keys?.length) return { ok: true };
    const r = await cl().run(['unset', ...keys]);
    if (r.ok) await (opts?.quick ? quickReload() : afterOverrideChange());
    return { ok: r.ok, error: r.error, data: r.data };
  });
  handle('ctl:reset', async (opts?: { quick?: boolean }) => {
    const pin = cl().sessionId(); // (connection pinning) the connection the confirmation is about
    if (!(await confirm('설정값 전체 되돌리기', '저장된 오버라이드를 모두 지우고 기본값으로 되돌립니다.', '재시작 후 봇에 반영됩니다.', '전부 되돌리기'))) {
      return { ok: false, cancelled: true };
    }
    const r = await cl().run(['reset'], { pin });
    if (r.ok) await (opts?.quick ? quickReload() : afterOverrideChange());
    return { ok: r.ok, error: r.error, data: r.data };
  });
  // [2026-11-13] account holdings snapshot with the bot's / hand-bought quantity (r016 holdings, read-only, no KIS call)
  handle('ctl:holdings', async () => {
    const off = needConn();
    if (off) return off;
    const r = await cl().run<HoldingsDoc>(['holdings']);
    return { ok: r.ok, error: r.error, data: r.data };
  });
  handle('ctl:history', async (n: number) => {
    const r = await cl().run<{ rows: HistoryRow[] }>(['history', '-n', String(Math.max(1, Math.min(500, Number(n) || 20)))]);
    return { ok: r.ok, error: r.error, data: r.data };
  });
  handle('ctl:watchlistGet', async () => {
    const r = await cl().run<WatchlistDoc>(['watchlist', 'get']);
    return { ok: r.ok, error: r.error, data: r.data };
  });
  /** [2026-11-11] after r004 was rewritten (watchlist set / apply): g011 subscribes the watchlist once at its start, so a list
   *  changed afterwards leaves the new codes without tick files (_009 1분봉 트리거 ABSTAIN_NO_FILE, empty tick chart) -> restart
   *  it right away with the current r004; then offer an r003 restart so the new list is watched now (held positions keep their
   *  sell evaluation - r003 restores today's positions from live_state and the account) */
  /** [2026-12-13] (Codex 28th re-review) the connection a watch-list write goes to - its restart offer is pinned to it */
  const here = () => ({ gen, host: deps.hostId?.() ?? '', sid: cl().sessionId() });
  const afterWatchlistWrite = async (r: { ok: boolean; error?: string; data?: WatchlistSetResult | null }, at?: { gen: number; host: string; sid?: string }) => {
    const moved = () => !!at && (at.gen !== gen || at.host !== (deps.hostId?.() ?? ''));
    const MOVED = '감시목록을 저장한 연결이 바뀌어 재시작하지 않았습니다.';
    // (connection pinning) nothing follows on another connection than the list was written on: the write's result, r003 unknown
    const leftEarly = () => ({ ok: r.ok, error: r.error, r003Restart: r.ok ? ('unknown' as const) : undefined, r003RestartError: r.ok ? MOVED : undefined, data: r.data });
    if (moved()) return leftEarly();
    // (Codex 29th re-review) a read of its own: its failure is the reason given with r003 'unknown'
    let { s: cur, err: curErr } = await ownRead(R016_TIMEOUT);
    if (moved()) return leftEarly();
    let collectorRestart: unknown = undefined;
    if (r.ok && cur?.collector?.running && (cur.collector.missing?.length || 0) > 0) {
      try {
        // (connection pinning) only on the connection the list was written on
        const x = await cl().run(['collector', 'restart'], { timeoutMs: R016_SERVICE_TIMEOUT, ...(at?.sid !== undefined ? { pin: at.sid } : {}) });
        collectorRestart = x.ok ? x.data : { ok: false, error: x.error };
      } catch (e) {
        collectorRestart = { ok: false, error: errMsg(e) };
      }
      ({ s: cur, err: curErr } = await ownRead(R016_TIMEOUT));
      if (moved()) return { ...leftEarly(), data: r.data && collectorRestart !== undefined ? { ...r.data, collector_restart: collectorRestart } : r.data };
    }
    // [2026-12-01] what happened to r003 - the caller reports it and never restarts again by itself (Codex review: a second
    // restart path raced this one and could start a bot that was stopped on purpose)
    let r003Restart: 'started' | 'declined' | 'not_running' | 'busy' | 'unknown' | 'failed' | 'unconfirmed' | undefined;
    let r003RestartError: string | undefined;
    // (Codex 16th re-review) the fresh status alone decides a restart (a stopped run's values must not restart a stopped bot);
    // running true -> offer the restart, false -> not_running, a status that does not say -> unknown (no restart)
    const curRun = cur ? botRunningOf({ status: cur }) : null;
    if (r.ok) r003Restart = !cur || curRun === null ? 'unknown' : curRun === false ? 'not_running' : state.busy ? 'busy' : 'declined';
    // (Codex 29th re-review) the reason of an 'unknown' from this first read
    if (r003Restart === 'unknown') r003RestartError = cur ? 'r003 실행 여부를 알 수 없습니다 (상태에 실행 여부 없음).' : curErr;
    if (r.ok && curRun === true && !state.busy) {
      if (await confirm('감시 다시 시작', '새 감시목록을 바로 감시하려면 r003을 재시작해야 합니다.', '지금 재시작할까요? (보유 종목은 재시작 후에도 계속 매도 평가합니다)', '재시작')) {
        // [2026-12-01 Codex review] r003 may have been stopped while the dialog was open: look again, never start a stopped bot;
        // the restart is awaited so the caller reports what really happened (a refused cross-host guard / failure included)
        if (state.busy) r003Restart = 'busy';
        else if (moved()) {
          // (Codex 28th re-review) the connection changed while the dialog was open: this answer was about the list written there
          r003Restart = 'unknown';
          r003RestartError = '감시목록을 저장한 연결이 바뀌어 재시작하지 않았습니다.';
        } else {
          const s = await service('restart', {}, true, true, at);
          // (Codex 20th re-review) the restart sent but the status after it not read -> unconfirmed (not started)
          r003Restart = s.ok && s.exitedAfterStart ? 'failed' : s.ok && s.startUnconfirmed ? 'unconfirmed' : s.ok ? 'started' : s.notRunning ? 'not_running' : s.notKnown ? 'unknown' : s.cancelled ? 'declined' : 'failed';
          if (s.ok && s.exitedAfterStart) r003RestartError = `재시작했지만 봇이 바로 종료했습니다 - ${s.exitedAfterStart}`;
          else if (!s.ok && !s.cancelled && !s.notRunning) r003RestartError = s.error; // (Codex 28th) notKnown passes its reason on
        }
      }
    }
    return {
      ok: r.ok,
      error: r.error,
      r003Restart,
      r003RestartError,
      data: r.data && collectorRestart !== undefined ? { ...r.data, collector_restart: collectorRestart } : r.data,
    };
  };
  handle('ctl:watchlistSet', async (rows: WatchEntry[]) => {
    const list = (rows || []).map((r) => ({ code: String(r.code || '').trim(), name: String(r.name || '').trim() }));
    const chk = checkWatchRows(list);
    const bad = Object.entries(chk.rows)[0];
    if (chk.list || bad) return { ok: false, error: chk.list || `${Number(bad[0]) + 1}행: ${bad[1]}` };
    const at = here(); // (connection pinning) before the confirmation: the connection it is about
    if (
      !(await confirm(
        '감시목록 저장',
        `감시목록을 ${list.length}종목으로 바꿉니다 (${deps.hostLabel()}).`,
        '기존 파일을 watchlist_backup/에 백업한 뒤 교체합니다. r003 재시작 후 반영되며, 장 마감 후 g002 선별(감시 종목 선별 작업)이 다시 씁니다.',
        '저장',
      ))
    ) {
      return { ok: false, cancelled: true };
    }
    // (connection pinning) the write goes only over the connection the confirmation was about
    const r = await cl().run<WatchlistSetResult>(['watchlist', 'set', '--stdin'], { stdin: watchlistStdin(list), pin: at.sid });
    return afterWatchlistWrite(r, at);
  });
  // [2026-11-27] per-method target symbols composed from the scan (server r031 / r016 `targets`): read the composition, change
  // the stored config (sizes, always-include / always-exclude, auto), apply it (r004 + the three target lists; native
  // confirmation here, then the same collector restart / r003 restart offer as a watchlist save). Applied by an r003 restart.
  handle('ctl:targetsGet', async (date?: string, method?: string) => {
    const nc = needConn();
    if (nc) return nc;
    const d = date && /^\d{8}$/.test(String(date)) ? ['--date', String(date)] : [];
    // [2026-12-21] one method's apply plan too (method_plan, its applied state)
    const m = method === 'rule' || method === 'edge' || method === 'vwap' ? ['--method', method] : [];
    const r = await cl().run<TargetsDoc>(['targets', 'get', ...d, ...m]);
    return { ok: r.ok || !!r.data, error: r.error, data: r.data };
  });
  // [2026-12-05] the per-method lists the bot traded with on a past day (read-only; rebuilt by r016 from the change history)
  handle('ctl:targetsHistory', async (date: string) => {
    const nc = needConn();
    if (nc) return nc;
    if (!/^\d{8}$/.test(String(date))) return { ok: false, error: '날짜 형식이 올바르지 않습니다.' };
    const r = await cl().run<{ ok: boolean; values?: Record<string, { codes: string[]; source: string }>; error?: string }>(['targets', 'history', '--date', String(date)]);
    return { ok: r.ok && !!r.data?.ok, error: r.error || r.data?.error, data: r.data };
  });
  handle('ctl:targetsConfig', async (patch: unknown) => {
    const nc = needConn();
    if (nc) return nc;
    if (!patch || typeof patch !== 'object' || Array.isArray(patch)) return { ok: false, error: '설정 형식이 올바르지 않습니다.' };
    const r = await cl().run<{ ok: boolean; config?: unknown; error?: string }>(['targets', 'config', '--stdin'], { stdin: JSON.stringify(patch) });
    return { ok: r.ok, error: r.error || r.data?.error, data: r.data };
  });
  handle('ctl:targetsApply', async (date?: string, shown?: string, method?: string) => {
    const nc = needConn();
    if (nc) return nc;
    const d = date && /^\d{8}$/.test(String(date)) ? ['--date', String(date)] : [];
    // [2026-12-21] (user: 방식 패널의 "구성 적용" = 그 방식만) one method: its list only, the others' stored lists stay
    if (method !== undefined && method !== 'rule' && method !== 'edge' && method !== 'vwap') return { ok: false, error: `알 수 없는 매매 방식: ${String(method)}` };
    const m = method ? ['--method', method] : [];
    // [Codex review] one client and one host for the whole flow: what is confirmed is stored on the host it was read from
    const client = cl();
    const host = deps.hostLabel();
    const myGen = gen; // bumped on every disconnect / run-mode switch
    const hostId = deps.hostId?.() ?? '';
    const sid = client.sessionId(); // (connection pinning) the connection the composition is read / confirmed on
    const moved = (): string | null =>
      myGen !== gen || client !== cl() || deps.hostLabel() !== host || (deps.hostId?.() ?? '') !== hostId || !deps.isConnected()
        ? '확인한 뒤 연결이 바뀌어 적용하지 않았습니다. 다시 시도하세요.'
        : null;
    // [Codex review] the read is bound to the same connection as the write: it is refused too when the target changed while it
    // waited in the queue (so a composition read on another host / root is never the one that gets confirmed)
    const pre = await client.run<TargetsDoc>(['targets', 'get', ...d, ...m], { guard: moved });
    // [Codex review] the composition the card showed must be the one confirmed and stored
    if (shown && pre.data?.composition?.digest && pre.data.composition.digest !== shown)
      return { ok: false, error: '구성이 화면에 보인 것과 달라졌습니다. 다시 확인한 뒤 적용하세요.', data: pre.data };
    const c = pre.data?.composition;
    if (!pre.data?.ok || !c) return { ok: false, error: pre.data?.error || pre.error || '구성을 읽지 못했습니다.', data: pre.data };
    if (!c.digest) return { ok: false, error: '서버가 구성 확인값(digest)을 주지 않아 적용할 수 없습니다 (봇 코드 갱신 필요).', data: pre.data };
    const plan = method ? pre.data.method_plan : undefined;
    if (method) {
      if (!plan) return { ok: false, error: '서버가 방식별 구성 적용을 모릅니다 (봇 코드 갱신 필요).', data: pre.data };
      if (!plan.ok || !plan.digest || !plan.lists || !plan.watch) return { ok: false, error: plan.error || '방식별 구성을 만들지 못했습니다.', data: pre.data };
    }
    if (method && plan?.ok && plan.lists && plan.watch) {
      const ko = TRADE_STRATEGY_KO[method as 'rule' | 'edge' | 'vwap'];
      const n = (k: string) => (plan.lists as Record<string, string[] | undefined>)[k]?.length ?? 0;
      const others = (['rule', 'edge', 'vwap'] as const).filter((x) => x !== method);
      const ov = Object.entries(plan.overlap || {}).filter(([, v]) => v && v.length);
      if (
        !(await confirm(
          '대상 종목 구성 적용',
          `${ko} 대상만 ${n(method)}종목으로 저장하고, 감시목록을 ${plan.watch.length}종목으로 맞춥니다 (${deps.hostLabel()}).`,
          `${others.map((x) => `${TRADE_STRATEGY_KO[x]} ${n(x)}종목`).join(' · ')}은 저장된 그대로 둡니다 (스캔 ${pre.data.date}).\n` +
            (plan.write?.includes('vrm') ? `VRM 매매 ${n('vrm')}종목도 함께 저장합니다 (VWAP 대상 따라가기 켜짐: VWAP 대상 + VRM 탭 추가 - 제외).\n` : `VRM 매매 ${n('vrm')}종목은 그대로 둡니다.\n`) +
            `감시목록 = 네 방식 대상의 합${plan.watch.length - new Set(Object.values(plan.lists).flat()).size > 0 ? ` + 09:30 예비 ${plan.watch.length - new Set(Object.values(plan.lists).flat()).size}종목` : ''} (지금 ${plan.watch_now ?? '?'}종목). 틱 수집 ${plan.tick_cap ?? c.tick_cap}종목 = 감시목록 앞(규칙 + VWAP).\n` +
            (plan.tick_short?.length ? `주의: 규칙 / VWAP 대상 ${plan.tick_short.length}종목은 틱 수집 밖이라 사지 못합니다.\n` : '') +
            // (Codex review 1) targets of the other methods that have tick slots now and lose them with this list
            (plan.tick_lost?.length
              ? `주의: 다른 방식(규칙 / VWAP)의 대상 ${plan.tick_lost.length}종목이 지금은 틱 수집 안인데 이 적용 뒤 밖으로 밀려 그 방식이 사지 못하게 됩니다: ${plan.tick_lost.join(', ')}\n`
              : '') +
            (ov.length && c.mode !== 'unified' ? `주의: 다른 방식의 저장 목록과 겹치는 종목: ${ov.map(([x, v]) => `${TRADE_STRATEGY_KO[x as 'rule' | 'edge' | 'vwap']} ${v!.length}`).join(', ')} (두 방식이 같은 종목을 살 수 있습니다).\n` : '') +
            `${ko}의 저장된 대상 목록(직접 지정한 것 포함)을 이 구성으로 덮어씁니다. 기존 감시목록은 백업됩니다. r003 재시작 후 적용됩니다.`,
          '적용',
        ))
      )
        return { ok: false, cancelled: true };
    } else if (
      !(await confirm(
        '대상 종목 구성 적용',
        `감시목록을 ${c.watch.length}종목으로 바꾸고 매매법별 대상을 저장합니다 (${deps.hostLabel()}).`,
        (c.mode === 'unified'
          ? // [2026-12-24] (user) unified: one common list for the four methods
            (() => {
              // (agy P2) the four lists can differ (a method's always-include / -exclude, the tick cut): say each count then
              const ls = c.lists as Partial<Record<string, string[]>>;
              const ns = (['rule', 'edge', 'vwap', 'vrm'] as const).map((m) => ls[m]?.length ?? 0);
              return ns.every((x) => x === ns[0])
                ? `4개 방식 공통: 규칙 · Edge AI · VWAP · VRM 모두 같은 ${ns[0]}종목`
                : `4개 방식 공통 (방식별 포함 / 제외 반영): 규칙 ${ns[0]} · Edge AI ${ns[1]} · VWAP ${ns[2]} · VRM ${ns[3]}종목`;
            })() +
            ` = 데이터작업 선별 ${c.a.length} + Edge AI 선별 ${c.edge_ai?.length ?? 0}` +
            `${(c.fill?.rule || 0) + (c.fill?.edge || 0) ? ` + 스캔 순위 채움 ${(c.fill?.rule || 0) + (c.fill?.edge || 0)}` : ''} (스캔 ${pre.data.date}). 한 종목은 먼저 산 방식만 보유합니다.\n` +
            `틱 수집 ${c.tick_cap}종목 = 감시목록 앞${c.no_tick.length ? ` (밖 ${c.no_tick.length}종목)` : ''}.\n` +
            (c.unified_warn?.length ? `주의: ${c.unified_warn.join(' / ')}\n` : '') +
            (c.tick_short?.length ? `주의: 규칙 / VWAP 대상 ${c.tick_short.length}종목(${c.tick_short.slice(0, 8).join(', ')}${c.tick_short.length > 8 ? ' ...' : ''})은 틱 수집 밖이라 사지 못합니다.\n` : '') +
            ((c.tick_cut?.vwap?.length || c.tick_cut?.vrm?.length) ? `주의: VWAP / VRM 항상 포함 ${new Set([...(c.tick_cut?.vwap || []), ...(c.tick_cut?.vrm || [])]).size}종목은 틱 수집 ${c.tick_cap}칸 밖이라 VWAP / VRM 대상에서 빠집니다.\n` : '')
          : c.mode === 'split'
          ? // [2026-11-30] split: every method its own selection (g060), none in two lists
            `방식별 분리: 규칙 매매 ${c.lists.rule.length}종목 (Select) · VWAP 매매 ${c.lists.vwap.length}종목 (VWAP 선별${c.vwap_fill ? `, 규칙이 남긴 틱 칸 +${c.vwap_fill}` : ''}) · Edge AI 매매 ${c.lists.edge.length}종목 (EdgeAI 선별), 스캔 ${pre.data.date}.\n` +
            `틱 수집 ${c.tick_cap}종목 = 감시목록 앞(규칙 + VWAP). 그 밖 ${c.no_tick.length - (c.tick_short?.length || 0)}종목은 Edge AI 대상(1분봉 판정)입니다.\n` +
            // [2026-12-01 Codex review] always-includes can push rule / VWAP codes past the tick slots - say so, do not claim otherwise
            (c.tick_short?.length
              ? `주의: 규칙 / VWAP 대상 ${c.tick_short.length}종목(${c.tick_short.slice(0, 8).join(', ')}${c.tick_short.length > 8 ? ' ...' : ''})은 틱 수집 밖이라 사지 못합니다.\n`
              : '')
          : `규칙 매매 ${c.lists.rule.length}종목 · Edge AI 매매 ${c.lists.edge.length}종목 · VWAP 매매 ${c.lists.vwap.length}종목 (선별 A ${c.a.length}종목 기준, 스캔 ${pre.data.date}).\n` +
            `틱 수집 ${c.tick_cap}종목 밖 ${c.no_tick.length}종목은 규칙 매매 · VWAP 매매가 사지 못합니다. 순위로 추가된 종목은 대부분 선별에서 탈락한 종목입니다.\n`) +
          // [2026-12-21] (user: "VRM 탭 고정") the VWAP 회복 모멘텀 list = the VRM tab (its codes at the end of the watchlist)
          (() => {
            const vrm = (c.lists as Partial<Record<string, string[]>>).vrm;
            if (!Array.isArray(vrm)) return '';
            // (user: VRM follows the VWAP list, r031 vrm_follow_vwap - default on)
            const follow = (pre.data.config as { vrm_follow_vwap?: boolean } | undefined)?.vrm_follow_vwap !== false;
            return vrm.length
              ? `VRM 매매 ${vrm.length}종목 (${follow ? 'VWAP 대상 + VRM 탭 추가 - 제외' : 'VRM 탭'}) - 이 종목만 신규 매수, 감시목록에 없던 종목은 끝에 추가.\n`
              : 'VRM 매매: VRM 탭 비어 있음 - 감시목록 전체를 판정합니다.\n';
          })() +
          (pre.data.active_size && c.watch.length > pre.data.active_size
            ? `r003 은 감시 종목 중 ${pre.data.active_size}종목을 동시에 감시하고 나머지 ${c.watch.length - pre.data.active_size}종목은 대기합니다.\n`
            : '') +
          '매매법별 저장된 대상 목록(직접 지정한 것 포함)을 이 구성으로 덮어씁니다. 기존 감시목록은 백업됩니다. r003 재시작 후 적용됩니다.',
        '적용',
      ))
    ) {
      return { ok: false, cancelled: true };
    }
    const why = moved();
    if (why) return { ok: false, error: why };
    // the server checks the digest again inside its write lock: nothing changes between this check and the writes
    const at = { gen: myGen, host: hostId, sid }; // (connection pinning) the connection the composition was read / confirmed on
    const r = await client.run<TargetsDoc & { watchlist?: WatchlistSetResult }>(['targets', 'apply', ...d, ...m, '--expect', method && plan?.digest ? plan.digest : c.digest], {
      timeoutMs: R016_SERVICE_TIMEOUT,
      guard: moved, // again at the moment the command is started (it may have waited in the queue)
      pin: sid,
    });
    let after: { r003Restart?: string; r003RestartError?: string } = {};
    if (r.ok && r.data?.ok) {
      after = await afterWatchlistWrite({ ok: true, data: r.data.watchlist || null }, at);
      void refreshPaper();
    }
    return { ok: r.ok && !!r.data?.ok, error: r.data?.error || r.error, data: r.data, r003Restart: after.r003Restart, r003RestartError: after.r003RestartError };
  });
  // [2026-11-17] pipeline card calendar: which dates already hold data (r016 `job dates`, read-only)
  handle('ctl:jobDates', async () => {
    const nc = needConn();
    if (nc) return nc;
    const r = await cl().run<JobDatesInfo>(['job', 'dates']);
    return { ok: r.ok, error: r.error, data: r.data };
  });
  // [2026-11-11] pipeline card of the data jobs tab: what the date folder holds (step defaults / refusals, picks list)
  handle('ctl:jobData', async (date: string) => {
    const nc = needConn();
    if (nc) return nc;
    if (!/^\d{8}$/.test(String(date))) return { ok: false, error: '날짜는 YYYYMMDD' };
    const r = await cl().run<JobDataInfo>(['job', 'data', '--date', date]);
    return { ok: r.ok, error: r.error, data: r.data };
  });
  // [2026-12-05] backfill card: the uncollected trading days of a range (read-only)
  handle('ctl:jobMissing', async (since: string, until: string, edgeOnly?: boolean) => {
    const nc = needConn();
    if (nc) return nc;
    if (!/^\d{8}$/.test(String(since)) || !/^\d{8}$/.test(String(until))) return { ok: false, error: '날짜는 YYYYMMDD' };
    const r = await cl().run<JobMissingInfo>(['job', 'missing', '--since', since, '--date', until, ...(edgeOnly ? ['--edge-only'] : [])]);
    return { ok: r.ok && !!r.data?.ok, error: r.data?.error || r.error, data: r.data };
  });


  // [2026-11-10] host role / tick collector / data jobs / doctor (same r016 commands on both hosts)
  /** run `fn` with the busy flag and the pinned client, after the cross-host guard (other host standby, this host primary).
   *  [2026-12-13] (Codex 32nd re-review) the connection is captured first (or `pin`, the one the caller decided on): the guard's role
   *  write and fn's command (send = its pin + guard) go only over it, and the command also not once the other host's changed */
  async function guarded<T>(label: string, fn: (c: R016Client, send: { pin: string; guard: () => string | null }) => Promise<T>, pin?: string): Promise<T | OpResult> {
    if (state.busy) return { ok: false, error: `다른 작업(${state.busy}) 진행 중입니다.` };
    const client = cl();
    const myGen = gen;
    const sid = client.sessionId();
    const MOVED_G = '연결이 바뀌어 취소했습니다 (명령 안 보냄).';
    if (pin !== undefined && pin !== sid) return { ok: false, error: MOVED_G };
    const sendGuard = () => (myGen === gen && deps.isConnected() && client === cl() && client.sessionId() === sid ? null : MOVED_G);
    push({ busy: label });
    try {
      let peerGuard: (() => string | null) | undefined;
      if (deps.beforeStart) {
        const g = await deps.beforeStart('start', client, sendGuard);
        if (!g.ok) return { ok: false, error: g.error, cancelled: g.cancelled };
        peerGuard = g.peerGuard;
      }
      const moved = sendGuard();
      if (moved) return { ok: false, error: moved };
      return await fn(client, { pin: sid, guard: () => sendGuard() ?? peerGuard?.() ?? null });
    } finally {
      push({ busy: null });
    }
  }
  handle('ctl:role', async (role?: 'primary' | 'standby') => {
    const nc = needConn();
    if (nc) return nc;
    if (role && role !== 'primary' && role !== 'standby') return { ok: false, error: `알 수 없는 역할: ${role}` };
    if (role) deps.forgetGuard?.(); // [2026-12-01] roles change: the next start checks the other host again
    if (role === 'primary') {
      // becoming primary = the same cross-host guard as an r003 start (other host checked and made standby, then this one primary)
      // (Codex 33rd re-review) the answer is read under the same guard: a connection changed since the check is no success
      const r = await guarded('role', async (c, send) => {
        const g = await c.run<RoleInfo>(['role', 'get'], { guard: send.guard });
        return { ok: g.ok, error: g.error, data: g.data };
      });
      await refreshStatus();
      return r;
    }
    const r = await cl().run<RoleInfo>(role ? ['role', 'set', role, '--note', 'AutoBotH'] : ['role', 'get']);
    if (role) await refreshStatus();
    return { ok: r.ok, error: r.error, data: r.data };
  });
  handle('ctl:collectorStart', async (force?: boolean) => {
    const nc = needConn();
    if (nc) return nc;
    // a g011 here while the other host still collects would fight over the KIS websocket (one session per appkey)
    const r = await guarded('collector', async (c, send) => {
      const x = await c.run(['collector', 'start', ...(force ? ['--force'] : [])], send);
      return { ok: x.ok, error: x.error, data: x.data };
    });
    if (!(r as OpResult).ok) deps.forgetGuard?.(); // [2026-12-01] a refused start (e.g. standby here): check again next time
    await refreshStatus();
    return r;
  });
  // pin [2026-12-13] (Codex 32nd re-review): the connection the extra codes were saved on (save then restart = one connection)
  handle('ctl:collectorRestart', async (pin?: string) => {
    const nc = needConn();
    if (nc) return nc;
    const r = await guarded(
      'collector',
      async (c, send) => {
        const x = await c.run(['collector', 'restart'], { timeoutMs: R016_SERVICE_TIMEOUT, ...send });
        return { ok: x.ok, error: x.error, data: x.data };
      },
      typeof pin === 'string' ? pin : undefined,
    );
    if (!(r as OpResult).ok) deps.forgetGuard?.();
    await refreshStatus();
    return r;
  });
  // [2026-11-16] 수집기 tab
  handle('ctl:collectorDetail', async (date?: string) => {
    const nc = needConn();
    if (nc) return nc;
    if (date && !/^\d{8}$/.test(date)) return { ok: false, error: '날짜는 YYYYMMDD' };
    const r = await cl().run<CollectorDetail>(['collector', 'detail', '--days', '60', ...(date ? ['--date', date] : [])], { timeoutMs: 60000 });
    if (!r.ok && /invalid choice/.test(`${r.error || ''}`)) return { ok: false, error: '서버의 AutoBot 이 이 기능보다 오래됐습니다 (r016 collector detail 없음) - git pull 필요' };
    return { ok: r.ok && !!r.data?.ok, error: r.data?.error || r.error, data: r.data };
  });
  handle('ctl:collectorStop', async () => {
    const nc = needConn();
    if (nc) return nc;
    if (state.busy) return { ok: false, error: `다른 작업(${state.busy}) 진행 중입니다.` };
    push({ busy: 'collector' });
    try {
      const r = await cl().run<{ stopped?: number[]; note?: string | null; r003_running?: boolean }>(['collector', 'stop'], { timeoutMs: 30000 });
      return { ok: r.ok, error: r.error, data: r.data };
    } finally {
      push({ busy: null });
      await refreshStatus();
    }
  });
  handle('ctl:collectorExtra', async (codes?: string[] | null) => {
    const nc = needConn();
    if (nc) return nc;
    if (codes === undefined || codes === null) {
      const r = await cl().run<TickExtra>(['collector', 'extra']);
      return { ok: r.ok, error: r.error, data: r.data };
    }
    if (!Array.isArray(codes) || codes.length > 40 || !codes.every((c) => validTickCode(String(c)))) return { ok: false, error: '종목코드는 6자리, 최대 40개' };
    const sid = cl().sessionId(); // (Codex 32nd re-review) the write is pinned to it - a restart right after goes there too
    const r = await cl().run<TickExtra>(['collector', 'extra', '--set', ...codes.map(String)], { pin: sid });
    return { ok: r.ok, error: r.data && (r.data as { error?: string }).error ? (r.data as { error?: string }).error : r.error, data: r.data, sid };
  });
  // expect [2026-12-13] (Codex 32nd re-review): the plan the user confirmed (its connection and dates) - a delete goes only over that
  // connection and only while the plan read there again still names the same dates
  handle('ctl:collectorPrune', async (keepDays: number, apply?: boolean, expect?: { sid?: string; dates?: string[] }) => {
    const nc = needConn();
    if (nc) return nc;
    const n = Math.floor(Number(keepDays));
    if (!Number.isFinite(n) || n < 1) return { ok: false, error: '보관 일수는 숫자' };
    const plan = async (sid: string) => {
      const r = await cl().run<CollectorPrune>(['collector', 'prune', '--keep-days', String(n)], { timeoutMs: 120000 });
      if (cl().sessionId() !== sid) return { ok: false, error: '연결이 바뀌어 계획을 쓰지 않았습니다. 다시 미리보기 하세요.' };
      return { ok: r.ok && !!r.data?.ok, error: r.data?.error || r.error, data: r.data, sid };
    };
    if (!apply) return plan(cl().sessionId());
    const want = expect && typeof expect.sid === 'string' && Array.isArray(expect.dates) ? { sid: expect.sid, dates: expect.dates.map(String).sort() } : null;
    if (!want) return { ok: false, error: '미리보기한 삭제 계획 없이 삭제하지 않습니다.' };
    if (cl().sessionId() !== want.sid) return { ok: false, error: '미리보기 뒤 연결이 바뀌어 삭제하지 않았습니다. 다시 미리보기 하세요.' };
    const p = await plan(want.sid);
    if (!p.ok || !p.data) return { ok: false, error: p.error || '삭제 계획을 다시 읽지 못해 삭제하지 않았습니다.' };
    const now = p.data.delete.map((x) => x.date).sort();
    if (now.join(',') !== want.dates.join(',')) return { ok: false, error: '삭제 대상이 미리보기와 달라져 삭제하지 않았습니다. 다시 미리보기 하세요.', data: p.data };
    const r = await cl().run<CollectorPrune>(['collector', 'prune', '--keep-days', String(n), '--apply'], { timeoutMs: 120000, pin: want.sid });
    return { ok: r.ok && !!r.data?.ok, error: r.data?.error || r.error, data: r.data };
  });
  handle('ctl:jobs', async () => {
    const nc = needConn();
    if (nc) return nc;
    const r = await cl().run<JobList>(['job', 'list']);
    return { ok: r.ok, error: r.error, data: r.data };
  });
  handle('ctl:jobStart', async (name: string, opts: JobStartOpts) => {
    const nc = needConn();
    if (nc) return nc;
    if (!JOB_NAMES.includes(name)) return { ok: false, error: `알 수 없는 작업: ${name}` };
    const o = opts || {};
    const args = ['job', 'start', name];
    if (o.date) {
      if (!/^\d{8}$/.test(o.date)) return { ok: false, error: '날짜는 YYYYMMDD' };
      args.push('--date', o.date);
    }
    if (o.workers) args.push('--workers', String(Math.max(1, Math.min(32, Math.floor(Number(o.workers)) || 1))));
    if (o.edgeAi) args.push('--edge-ai');
    if (o.tradingDayOnly) args.push('--trading-day-only');
    if (name === 'backfill') {
      if (!o.since || !/^\d{8}$/.test(o.since)) return { ok: false, error: '시작일은 YYYYMMDD' };
      args.push('--since', o.since);
      if (o.days) args.push('--days', String(Math.max(1, Math.min(400, Math.floor(Number(o.days)) || 1))));
      if (o.edgeOnly) args.push('--edge-only'); // [2026-12-06] Edge AI codes only (g013 --edge-codes -> g001 --codes-file)
    }
    if (name === 'unarchive') {
      // [2026-12-07] restore the archived days of since .. date (g063 --restore)
      if (!o.since || !/^\d{8}$/.test(o.since)) return { ok: false, error: '시작일은 YYYYMMDD' };
      args.push('--since', o.since);
    }
    // [2026-11-11] pipeline steps: a step set to false is skipped (r021 --no-*); undefined keeps the server default (on)
    const stepOn = (k: 'collect' | 'scan' | 'apply') => o[k] !== false;
    for (const k of ['collect', 'scan', 'apply'] as const) if (!stepOn(k)) args.push(`--no-${k}`);
    // [2026-11-11] the scan step mails its picks (g002 --notify-email) - nothing to send without the scan step
    if (o.email && stepOn('scan') && (name === 'postclose' || name === 'scan')) args.push('--email');
    // [2026-12-13] (Codex 14th re-review) the same reading of the bot as the app (a status without its running field = running)
    const pin = cl().sessionId(); // (connection pinning) the connection the job was asked for (and its confirmation is about)
    if (!o.noConfirm && botRunningOf(state) === true) {
      const notes: string[] = [];
      if (name === 'backfill') notes.push('미수집일 수집(g001)은 날짜마다 KIS API를 많이 호출해 r003의 시세 조회와 호출 한도를 나눠 씁니다.');
      if ((name === 'collect' || name === 'postclose') && stepOn('collect')) notes.push('① 데이터 수집(g001)은 KIS API를 많이 호출해 r003의 시세 조회와 호출 한도를 나눠 씁니다.');
      if ((name === 'scan' || name === 'postclose') && stepOn('apply')) {
        notes.push('③ 감시목록 반영(r004)은 감시목록을 덮어씁니다 - 지금 감시 중인 종목이 다음 실행/재시작부터 바뀝니다. 감시목록을 그대로 두려면 ③을 끄세요.');
      }
      if (notes.length && !(await confirm('데이터 작업', 'r003이 실행 중입니다.', `${notes.join(' ')} 그래도 시작할까요?`, '시작'))) {
        return { ok: false, cancelled: true };
      }
    }
    const r = await cl().run(args, { timeoutMs: R016_JOB_TIMEOUT, pin });
    return { ok: r.ok, error: r.error, data: r.data };
  });
  handle('ctl:jobStop', async (name: string) => {
    const nc = needConn();
    if (nc) return nc;
    if (!JOB_NAMES.includes(name)) return { ok: false, error: `알 수 없는 작업: ${name}` };
    const r = await cl().run(['job', 'stop', name], { timeoutMs: R016_JOB_TIMEOUT });
    return { ok: r.ok, error: r.error, data: r.data };
  });
  handle('ctl:jobLog', async (name: string, n?: number) => {
    const nc = needConn();
    if (nc) return nc;
    if (!JOB_NAMES.includes(name)) return { ok: false, error: `알 수 없는 작업: ${name}` };
    const r = await cl().run<JobLog>(['job', 'log', name, '-n', String(Math.max(10, Math.min(2000, Number(n) || 200)))]);
    return { ok: r.ok, error: r.error, data: r.data };
  });
  handle('ctl:doctor', async () => {
    const nc = needConn();
    if (nc) return nc;
    const r = await cl().run<DoctorReport>(['doctor']);
    return { ok: !!r.data, error: r.data ? undefined : r.error, data: r.data };
  });

  return {
    startPolling,
    stopPolling,
    refreshStatus,
    refreshNxt,
    refreshPaper,
    /** start / stop / restart without the renderer (scheduler) - confirmations still apply unless skipConfirm */
    service,
    status: () => state.status,
    /** [2026-12-13] (Codex 35th re-review) the connection the shown status was read on ('' before any) */
    statusSid: () => (state.status ? lastOkHost : ''),
    /** [2026-12-13] the bot running / stopped / not known, read as the screens do (botRunningOf) */
    botRunning: () => botRunningOf(state),
    nxt: () => state.nxt,
    /** a service verb is running (the run mode must not change under it) */
    busy: () => !!state.busy,
    /** disconnect / run-mode switch: forget the old host's state and drop its answers still in flight */
    clear: () => {
      gen++;
      statusInFlight = null;
      push({ status: null, statusAt: undefined, error: undefined, nxt: undefined, paper: undefined, strategy: undefined, autoSell: undefined, autoSellScope: undefined, paperLogOnly: undefined, ruleBuy: undefined, rulePaperMode: undefined, ruleVariant: undefined, vwapMode: undefined, vwapExit: undefined, vwapLive: undefined, vwapLiveLimits: undefined, vwapRebound: undefined, vrm: undefined, edgeLive: undefined, edgeLiveLimits: undefined, ruleExit: undefined, edgeExit: undefined, adaptiveExit: undefined, strategyLimits: undefined, strategySell: undefined, targets: undefined, exitWhenOff: undefined, dayClose: undefined, offHolds: undefined, lastAction: undefined });
    },
  };
}
