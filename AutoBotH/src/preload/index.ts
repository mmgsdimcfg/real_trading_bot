/*
 * Update log
 * - [2026-12-13] type=fix - (Codex 20th re-review) ctlService answers startUnconfirmed; r003Restart 'unconfirmed' (the restart sent,
 *   the status after it not read)
 * - [2026-12-13] type=fix - (Codex 18th re-review) ctlService answers stopUnconfirmed (a stop sent, the status after it not read);
 *   watchlistSet answers r003Restart / r003RestartError (what happened to r003 after the save); peerStop answers stopUnconfirmed
 * - [2026-12-06] type=feat - ctlJobMissing edgeOnly (r016 job missing --edge-only)
 * - [2026-11-04] type=feat - v2 bridge: window.api (settings, connection, day selection, conditions, snapshots, timelines) and
 *   window.updater for the shared update dialog. Read-only by design - no channel writes to the server
 * - [2026-11-05] type=feat - r003 remote control channels (ctl:*): state/status, service start/stop/restart, schema, set/unset/
 *   reset, history, watchlist get/set. They only reach the main process, which runs r016_control.py (confirmations are shown
 *   by main, so the renderer cannot skip them)
 * - [2026-11-05] type=feat - getPrice (price:get) for the timeline price chart
 * - [2026-11-06] type=feat - getQuote (market:quote) for the chart tab's current price / order book
 * - [2026-11-07] type=feat - setReplayCursor (replay:cursor) for the past-day time replay bar
 * - [2026-11-06] type=feat - window.winCtl (title-bar window buttons) and window.appAbout (shared About dialog of the ☰ menu)
 * - [2026-11-10] type=feat - Local mode channels: ctl:role / ctl:collectorStart / ctl:jobs / ctl:jobStart / ctl:jobStop / ctl:jobLog /
 *   ctl:doctor, peer:* (the other host: status, role, stop, doctor, watchlist copy, KIS config import), settings:localCheck,
 *   folder/file pickers with a title, scheduler state ('sched')
 * - [2026-11-11] type=feat - ctlJobData (ctl:jobData) for the pipeline card of the data jobs tab (ctlPicksApply existed for a few
 *   hours and was dropped - r004 is written by the job's apply step)
 * - [2026-11-17] type=feat - ctlJobDates (ctl:jobDates): saved date folders for the data jobs tab's calendar
 * - [2026-12-05] type=feat - ctlJobMissing (ctl:jobMissing): uncollected trading days of a range (backfill job)
 */

import type { StrategyEvalRowX } from '../shared/sideTimeline';
import type { RangeResults } from '../shared/rangeResults';
import { contextBridge, ipcRenderer } from 'electron';
import type { EdgeModelInfo, PaperStatus, PaperTrade } from '../shared/paper';
import type { LiveQuote } from '../shared/liveQuote';
import type { AppStatus, ConditionsDoc, ConfirmRequest, Settings, Snapshot } from '../shared/types';
import type { MarketQuote, PriceRequest, PriceResponse, ServerBars } from '../shared/price';
import type {
  ControlState,
  DoctorReport,
  HistoryRow,
  HoldingsDoc,
  JobDataInfo,
  JobDatesInfo,
  JobList,
  JobMissingInfo,
  JobLog,
  JobStartOpts,
  LocalEnvStatus,
  LocalSyncOptions,
  LocalSyncResult,
  R016Status,
  RiskProfile,
  RoleInfo,
  SchemaDoc,
  ServiceResult,
  SetResult,
  WatchEntry,
  WatchlistDoc,
  WatchlistSetResult,
  CollectorDetail,
  CollectorPrune,
  TickExtra,
} from '../shared/control';
import type { SchedState } from '../main/scheduler';

export interface CtlResult<T> {
  ok: boolean;
  error?: string;
  cancelled?: boolean;
  data?: T | null;
  /** [2026-12-13] (Codex 32nd re-review) the connection the call went over (collector extra save / prune plan) */
  sid?: string;
}

const on = <T>(ch: string, cb: (d: T) => void) => {
  const h = (_e: unknown, d: T) => cb(d);
  ipcRenderer.on(ch, h);
  return () => ipcRenderer.removeListener(ch, h);
};

const api = {
  appVersion: ipcRenderer.sendSync('get-app-version') as string,
  getSettings: () => ipcRenderer.invoke('settings:get'),
  saveSettings: (s: Settings) => ipcRenderer.invoke('settings:save', s),
  pickKey: () => ipcRenderer.invoke('dialog:pickKey'),
  pickFolder: () => ipcRenderer.invoke('dialog:pickFolder'),
  /** connect, then open `ymd` (past date) or the server's today */
  connect: (ymd?: string) => ipcRenderer.invoke('conn:connect', ymd),
  disconnect: () => ipcRenderer.invoke('conn:disconnect'),
  /** replay = true: open today like a past day (read once), so the replay bar works on it */
  openDay: (ymd: string, replay?: boolean) => ipcRenderer.invoke('day:open', ymd, replay),
  openLocal: (dir: string) => ipcRenderer.invoke('day:openLocal', dir),
  listDates: () => ipcRenderer.invoke('day:listDates'),
  getConditions: () => ipcRenderer.invoke('conditions:get'),
  refreshConditions: () => ipcRenderer.invoke('conditions:refresh'),
  getSnapshot: () => ipcRenderer.invoke('snapshot:get'),
  getStatus: () => ipcRenderer.invoke('status:get'),
  getTimeline: (code: string) => ipcRenderer.invoke('timeline:get', code),
  /** past-day replay: show the state at ts (epoch ms), null = whole day */
  setReplayCursor: (ts: number | null): Promise<{ ok: boolean; error?: string }> => ipcRenderer.invoke('replay:cursor', ts),
  getPrice: (req: PriceRequest): Promise<PriceResponse> => ipcRenderer.invoke('price:get', req),
  /** Edge-AI-only paper trades of a day (server r022) */
  getPaper: (date: string, book?: string): Promise<{ ok: boolean; trades: PaperTrade[]; error?: string }> => ipcRenderer.invoke('paper:get', date, book),
  /** [2026-11-27] per-bar evaluation trace rows of a side strategy for one symbol (total = rows of the day for every symbol) */
  getStrategyEvalLatest: (date: string, strategy: string, upTo?: number | null): Promise<{ ok: boolean; last: Record<string, StrategyEvalRowX>; count: Record<string, number>; total: number; error?: string }> =>
    ipcRenderer.invoke('strategy:evalLatest', date, strategy, upTo ?? null),
  getStrategyEvals: (date: string, strategy: string, code: string): Promise<{ ok: boolean; rows: StrategyEvalRowX[]; total?: number; error?: string }> =>
    ipcRenderer.invoke('strategy:evals', date, strategy, code),
  /** [2026-11-27] save a text (CSV export) to a file the user picks in the save dialog */
  saveText: (defaultName: string, text: string): Promise<{ ok: boolean; path?: string; canceled?: boolean; error?: string }> => ipcRenderer.invoke('file:saveText', defaultName, text),
  /** [2026-11-27] results per trading method and mode of every day in [from, to] (YYYYMMDD); budget = per-order KRW for paper sizing */
  getRulePaper: (date: string): Promise<import('../shared/ruleReplay').RulePaperBooks> => ipcRenderer.invoke('rulePaper:get', date),
  getRulePaperStatus: (date: string, variant?: 'normal' | 'extended'): Promise<{ ok: boolean; status: import('../shared/ruleReplay').RulePaperStatus | null; error?: string }> =>
    ipcRenderer.invoke('rulePaper:status', date, variant),
  runRulePaper: (date: string): Promise<{ ok: boolean; error?: string }> => ipcRenderer.invoke('rulePaper:run', date),
  getRangeResults: (from: string, to: string, budget?: number): Promise<RangeResults> => ipcRenderer.invoke('results:range', from, to, budget),
  /** [2026-11-19] status of every paper-traded symbol of a day (server r022; null = no status file) */
  getPaperStatus: (date: string, book?: string): Promise<{ ok: boolean; status: PaperStatus | null; error?: string }> => ipcRenderer.invoke('paper:status', date, book),
  /** the Edge AI model the bot uses now (null = none published) */
  getTrainingHistory: (role: import('../shared/training').EdgeRole): Promise<import('../shared/training').TrainingResult> => ipcRenderer.invoke('edge:history', role),
  getEdgeModel: (): Promise<{ ok: boolean; model: EdgeModelInfo | null; split?: import('../shared/edgePlan').EdgeSplitInfo | null; error?: string }> => ipcRenderer.invoke('edge:model'),
  /** current price per watched symbol (r003 quote log); upTo = replay cursor of a past day */
  getQuotes: (date: string, upTo?: number | null): Promise<Record<string, LiveQuote>> => ipcRenderer.invoke('quotes:get', date, upTo),
  chartContext: (code:string,period:string): Promise<import('../shared/chartContext').ContextData> => ipcRenderer.invoke('market:chart-context',code,period),
  getQuote: (code: string): Promise<{ ok: boolean; data?: MarketQuote; error?: string; unsupported?: boolean }> => ipcRenderer.invoke('market:quote', code),
  /** [2026-12-22] (HtsH chart window) the bot's N-tick bars of today's tick file (r016 bars --kind tick); since = refresh from that bar */
  getTickBars: (req: { code: string; date: string; ticks: number; since?: string }): Promise<{ ok: boolean; data?: ServerBars; gen?: string; error?: string; noFile?: boolean; offline?: boolean }> =>
    ipcRenderer.invoke('market:tickBars', req),
  onStatus: (cb: (s: AppStatus) => void) => on('status', cb),
  onSnapshot: (cb: (s: Snapshot | null) => void) => on('snapshot', cb),
  onConditions: (cb: (c: ConditionsDoc) => void) => on('conditions', cb),

  // r003 remote control (r016_control.py)
  ctlState: (): Promise<ControlState> => ipcRenderer.invoke('ctl:state'),
  ctlStatus: (): Promise<ControlState> => ipcRenderer.invoke('ctl:status'),
  ctlService: (verb: 'start' | 'stop' | 'restart', opts: { dryRun?: boolean; profile?: RiskProfile }): Promise<CtlResult<ServiceResult> & { stopUnconfirmed?: boolean; startUnconfirmed?: boolean }> =>
    ipcRenderer.invoke('ctl:service', verb, opts),
  ctlSchema: (all: boolean): Promise<CtlResult<SchemaDoc>> => ipcRenderer.invoke('ctl:schema', all),
  /** quick [2026-12-01]: answer after the mode states are read again (switches); the rest is re-read in the background */
  ctlSet: (changes: Record<string, unknown>, opts?: { quick?: boolean }): Promise<CtlResult<SetResult>> => ipcRenderer.invoke('ctl:set', changes, opts),
  ctlUnset: (keys: string[], opts?: { quick?: boolean }): Promise<CtlResult<unknown>> => ipcRenderer.invoke('ctl:unset', keys, opts),
  ctlReset: (opts?: { quick?: boolean }): Promise<CtlResult<unknown>> => ipcRenderer.invoke('ctl:reset', opts),
  ctlHistory: (n: number): Promise<CtlResult<{ rows: HistoryRow[] }>> => ipcRenderer.invoke('ctl:history', n),
  ctlHoldings: (): Promise<CtlResult<HoldingsDoc>> => ipcRenderer.invoke('ctl:holdings'),
  watchlistGet: (): Promise<CtlResult<WatchlistDoc>> => ipcRenderer.invoke('ctl:watchlistGet'),
  watchlistSet: (rows: WatchEntry[]): Promise<CtlResult<WatchlistSetResult> & { r003Restart?: 'started' | 'declined' | 'not_running' | 'busy' | 'unknown' | 'failed' | 'unconfirmed'; r003RestartError?: string }> =>
    ipcRenderer.invoke('ctl:watchlistSet', rows),
  /** [2026-11-27] per-method target symbols composed from the scan: read / change the stored config / apply (confirmed in a native dialog) */
  targetsGet: (date?: string, method?: 'rule' | 'edge' | 'vwap'): Promise<CtlResult<import('../shared/methodUnits').TargetsDoc>> =>
    ipcRenderer.invoke('ctl:targetsGet', date, method),
  /** [2026-12-05] the per-method lists the bot traded with on `date` (YYYYMMDD), from the change history */
  targetsHistory: (date: string): Promise<CtlResult<{ ok: boolean; date?: string; values?: Record<string, { codes: string[]; source: string }>; error?: string }>> =>
    ipcRenderer.invoke('ctl:targetsHistory', date),
  targetsConfig: (patch: Record<string, unknown>): Promise<CtlResult<{ ok: boolean; config?: import('../shared/methodUnits').TargetsConfig; error?: string }>> =>
    ipcRenderer.invoke('ctl:targetsConfig', patch),
  /** r003Restart: what the main process did about r003 after the apply (it offers the restart itself; callers only report it) */
  targetsApply: (
    date?: string,
    shown?: string,
    /** [2026-12-21] one method only (rule / edge / vwap); absent = every method */
    method?: 'rule' | 'edge' | 'vwap',
  ): Promise<
    CtlResult<import('../shared/methodUnits').TargetsDoc> & {
      cancelled?: boolean;
      r003Restart?: 'started' | 'declined' | 'not_running' | 'busy' | 'unknown' | 'failed' | 'unconfirmed';
      r003RestartError?: string;
    }
  > =>
    ipcRenderer.invoke('ctl:targetsApply', date, shown, method),
  onControl: (cb: (s: ControlState) => void) => on('control', cb),

  // [2026-11-10] local mode: host role, tick collector, data jobs, doctor (connected host)
  ctlRole: (role?: 'primary' | 'standby'): Promise<CtlResult<RoleInfo>> => ipcRenderer.invoke('ctl:role', role),
  ctlCollectorStart: (force?: boolean): Promise<CtlResult<unknown>> => ipcRenderer.invoke('ctl:collectorStart', force),
  /** [2026-11-11] stop g011 and start it again with the current watchlist (r016 collector restart) */
  ctlCollectorRestart: (pin?: string): Promise<CtlResult<{ restarted?: boolean; pid?: number; window?: string }>> => ipcRenderer.invoke('ctl:collectorRestart', pin),
  /** [2026-11-16] 수집기 tab (r016 collector detail / stop / extra / prune) */
  ctlCollectorDetail: (date?: string): Promise<CtlResult<CollectorDetail>> => ipcRenderer.invoke('ctl:collectorDetail', date),
  ctlCollectorStop: (): Promise<CtlResult<{ stopped?: number[]; note?: string | null; r003_running?: boolean }>> => ipcRenderer.invoke('ctl:collectorStop'),
  ctlCollectorExtra: (codes?: string[] | null): Promise<CtlResult<TickExtra>> => ipcRenderer.invoke('ctl:collectorExtra', codes ?? null),
  // [2026-12-13] expect: the confirmed plan (its connection + dates) - a delete needs it (Codex 32nd re-review)
  ctlCollectorPrune: (keepDays: number, apply?: boolean, expect?: { sid?: string; dates: string[] }): Promise<CtlResult<CollectorPrune>> => ipcRenderer.invoke('ctl:collectorPrune', keepDays, !!apply, expect),
  ctlJobs: (): Promise<CtlResult<JobList>> => ipcRenderer.invoke('ctl:jobs'),
  ctlJobStart: (name: string, opts: JobStartOpts): Promise<CtlResult<unknown>> => ipcRenderer.invoke('ctl:jobStart', name, opts),
  ctlJobStop: (name: string): Promise<CtlResult<unknown>> => ipcRenderer.invoke('ctl:jobStop', name),
  ctlJobLog: (name: string, n?: number): Promise<CtlResult<JobLog>> => ipcRenderer.invoke('ctl:jobLog', name, n),
  /** [2026-11-11] the date folder's collected data + g002 picks (r016 job data) - pipeline step defaults / refusals */
  ctlJobData: (date: string): Promise<CtlResult<JobDataInfo>> => ipcRenderer.invoke('ctl:jobData', date),
  ctlJobDates: (): Promise<CtlResult<JobDatesInfo>> => ipcRenderer.invoke('ctl:jobDates'),
  ctlJobMissing: (since: string, until: string, edgeOnly?: boolean): Promise<CtlResult<JobMissingInfo>> => ipcRenderer.invoke('ctl:jobMissing', since, until, !!edgeOnly),
  ctlDoctor: (): Promise<CtlResult<DoctorReport>> => ipcRenderer.invoke('ctl:doctor'),
  // the other host (local mode: Raspberry Pi, remote mode: this PC)
  peerInfo: (): Promise<{ kind: 'remote' | 'local'; label: string }> => ipcRenderer.invoke('peer:info'),
  peerStatus: (): Promise<CtlResult<R016Status> & { notConfigured?: boolean }> => ipcRenderer.invoke('peer:status'),
  // [2026-12-13] sid: the other host's connection the shown status was read on (peerStatus().sid) - Codex 35th re-review
  peerRole: (role?: 'primary' | 'standby', sid?: string): Promise<CtlResult<RoleInfo>> => ipcRenderer.invoke('peer:role', role, sid),
  peerStop: (): Promise<CtlResult<unknown> & { stopUnconfirmed?: boolean }> => ipcRenderer.invoke('peer:stop'),
  peerDoctor: (): Promise<CtlResult<DoctorReport>> => ipcRenderer.invoke('peer:doctor'),
  peerSyncWatchlist: (): Promise<CtlResult<WatchlistSetResult> & { count?: number }> => ipcRenderer.invoke('peer:syncWatchlist'),
  peerImportKis: (): Promise<{ ok: boolean; error?: string; cancelled?: boolean; path?: string }> => ipcRenderer.invoke('peer:importKis'),
  localCheck: (s?: Settings): Promise<{ problem: string; paths: { root: string; codeDir: string; r016: string; python: string; runtime: string } }> =>
    ipcRenderer.invoke('settings:localCheck', s),
  localEnvStatus: (s?: Settings): Promise<LocalEnvStatus> => ipcRenderer.invoke('settings:localEnvStatus', s),
  localBootstrap: (opts: LocalSyncOptions): Promise<LocalSyncResult> => ipcRenderer.invoke('settings:localBootstrap', opts),
  localUpdate: (opts: LocalSyncOptions): Promise<LocalSyncResult> => ipcRenderer.invoke('settings:localUpdate', opts),
  pickFolderTitled: (title: string): Promise<string | null> => ipcRenderer.invoke('dialog:pickFolder', title),
  pickFile: (title: string): Promise<string | null> => ipcRenderer.invoke('dialog:pickFile', title),
  schedState: (): Promise<SchedState> => ipcRenderer.invoke('sched:get'),
  onSched: (cb: (s: SchedState) => void) => on('sched', cb),
  // [2026-11-11] app-styled confirmations asked by the main process (control.ts askConfirm)
  onConfirm: (cb: (req: ConfirmRequest) => void) => on('confirm:ask', cb),
  answerConfirm: (id: number, ok: boolean) => ipcRenderer.send('confirm:answer', id, ok),
};

export type Api = typeof api;

contextBridge.exposeInMainWorld('api', api);

// custom title bar window buttons
// [2026-11-27] alert / confirm through the main process (renderer main.tsx replaces window.alert / window.confirm with these)
contextBridge.exposeInMainWorld('nativeDialog', {
  alert: (text: string): void => void ipcRenderer.sendSync('dialog:native', 'alert', String(text ?? '')),
  confirm: (text: string): boolean => ipcRenderer.sendSync('dialog:native', 'confirm', String(text ?? '')) === true,
});

contextBridge.exposeInMainWorld('winCtl', {
  minimize: () => ipcRenderer.send('win-minimize'),
  toggleMaximize: () => ipcRenderer.send('win-toggle-maximize'),
  close: () => ipcRenderer.send('win-close'),
  isMaximized: (): Promise<boolean> => ipcRenderer.invoke('win-is-maximized'),
  onMaximized: (cb: (m: boolean) => void) => on('win-maximized-changed', cb),
});

// shared About dialog (app-menu.js looks for window.appAbout in contextIsolation apps)
contextBridge.exposeInMainWorld('appAbout', {
  info: () => ipcRenderer.invoke('app-about:info'),
  openWebsite: () => ipcRenderer.invoke('app-about:open-website'),
  contact: (msg: unknown) => ipcRenderer.invoke('app-about:contact', msg),
  copyEmail: () => ipcRenderer.invoke('app-about:copy-email'),
});

contextBridge.exposeInMainWorld('updater', {
  check: () => ipcRenderer.invoke('update-check'),
  download: () => ipcRenderer.invoke('update-download'),
  install: () => ipcRenderer.send('update-install'),
  cancel: () => ipcRenderer.send('update-cancel'),   // [2026-11-23] new update dialog
  onAvailable: (cb: (info: unknown) => void) => ipcRenderer.on('update-available', (_e, info) => cb(info)),
  onProgress: (cb: (p: unknown) => void) => ipcRenderer.on('update-progress', (_e, p) => cb(p)),
});
