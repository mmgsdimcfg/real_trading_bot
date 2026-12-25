/*
 * Update log
 * - [2026-12-14] type=fix - (Codex 40th re-review) the copy checks its setting again after the job list and when the write leaves the
 *   queue; the collector restart record is kept per place (a restart elsewhere does not forget this place's)
 * - [2026-12-13] type=fix - (Codex 39th re-review) the copy waits for the next tick when the connection changed during this one (and
 *   reads the copy setting again); the collector restart is remembered per place (paths / target), not per connection
 * - [2026-12-13] type=fix - (Codex 37th re-review) a connection changed during the tick -> the post-close job waits for the next tick
 * - [2026-12-13] type=fix - (Codex 36th re-review) waiting for this connection's status does not use up the 5-min collector check
 *   (the next tick looks again); the post-close branch reads the connection / status again right before its job start
 * - [2026-12-13] type=fix - (Codex 35th re-review) deps.statusSid: a status read over another connection (local root changed, not
 *   read again yet) starts / restarts no collector and no post-close job; their commands are pinned to the connection checked
 * - [2026-12-13] type=fix - (Codex 34th re-review) a restart answered ok without restarted shows its note / window (not "재시작")
 * - [2026-12-13] type=fix - (Codex 33rd re-review) the missed-codes restart key only when the server says restarted (an old g011 that
 *   did not exit in time answers ok without it)
 * - [2026-12-13] type=fix - (Codex 32nd re-review) the missed-codes restart key is kept only after a restart that ran (a refused /
 *   failed one is tried again) and names the connection; the watchlist copy after the post-close job goes only from the connection
 *   the job was read on (a run-mode switch while `job list` waited no longer turns the copy around)
 * - [2026-12-13] type=fix - (Codex 15th re-review) the post-close wait reads the bot through deps.botRunning (botRunningOf, as the
 *   screens): a status without its running field beside reported running values waits too (was started under the running bot)
 * - [2026-11-10] type=feat - Local-mode scheduler (replaces the Raspberry Pi cron while this PC is the main host; runs only while the
 *   app runs - the jobs it starts are detached and finish even if the app is closed):
 *   - tick collector: Mon-Fri 07:55-19:55 (KRX + NXT sessions, [2026-11-12] was 08:40-15:35) every 5 min r016 `collector start` (g022 rules on the PC: calendar window, standby refusal,
 *     no second g011)
 *   - post-close: once per day at/after settings.postcloseTime `job start postclose --trading-day-only [--edge-ai] [--email]`, never while
 *     r003 still runs (NXT session until 20:00)
 *   - after that job finished OK: copy the new watchlist to the standby Raspberry Pi (settings.syncWatchlistToPeer) so it can take
 *     over tomorrow
 * - [2026-11-11] type=fix - The 5-min collector check restarts a running g011 whose subscription misses watch codes
 *   (status.collector.missing - the watchlist changed after it started), so new watch symbols get tick files within 5 min
 * - [2026-11-10] type=fix - Codex review: the tick collector only on a host whose role is explicitly primary (set by a guarded r003
 *   start); every action re-checks that the local mode is still active; the watchlist copy is marked done only after it succeeded
 *   (retried every 10 min)
 * - [2026-11-11] type=feat - settings.postcloseEmail adds --email to the scheduled post-close job (g002 --notify-email: picks by mail)
 * - [2026-11-11] type=feat - The scheduled post-close job is started with --scheduled (state args.scheduled -> 자동 실행 in the jobs tab)
 * - [2026-11-19] type=fix - Start message uses the pipeline checkbox names (데이터 수집(g001) -> 종목 선별(g002) -> 감시목록 반영(r004))
 * - [2026-11-20] type=feat - deps.blockedBy: another app (AutoBotH / AutoBotHtsH on the same PC) holds the shared scheduler
 *   (sharedSched.ts) - this one stays off and says so
 * - [2026-11-20] type=feat - 운용 시간 (deps.nxtOn = r001 ENABLE_NXT_SESSION): regular session only -> collector check 08:45-15:35 and
 *   the post-close job at settings.postcloseTimeRegular (15:40); NXT -> 07:55-19:55 and settings.postcloseTime (20:10)
 * - [2026-12-05] type=fix - The collector restart for missing codes happens once per missing set: when the same codes are still
 *   missing after a restart, it is not repeated (r016 now counts only the first 40 watch codes, the KIS websocket limit - a
 *   90-code watchlist had restarted g011 every 5 minutes on 12-04, 114 times)
 * - [2026-12-05] type=fix - (user 2026-12-05) a failed / stopped post-close job no longer closes the day's watchlist copy: the
 *   scheduler keeps checking (every 5 min) and sends the watchlist when a later run of the same day ends done (12-04: the 20:05 run
 *   failed on 32 KIS timeouts, the 21:34 rerun finished, and the Raspberry Pi never got the new list). The next day's job ends it
 */

import { collectorWindow, localYmd, postcloseAt, postcloseDue, type JobList, type R016Status } from '../shared/control';
import { botRunningOf } from '../shared/strategy';
import type { Settings } from '../shared/types';
import type { R016Client } from './control';

export interface SchedState {
  enabled: boolean;
  lastCollectorAt?: number;
  lastCollectorMsg?: string;
  lastPostcloseMsg?: string;
  lastSyncMsg?: string;
}

export interface SchedDeps {
  active: () => boolean;
  settings: () => Settings;
  client: () => R016Client;
  status: () => R016Status | null;
  /** [2026-12-13] (Codex 35th re-review) the connection status() was read on - the scheduler acts on it only over that connection */
  statusSid?: () => string;
  /** [2026-12-13] the bot running / stopped / not known as the screens read it (control.botRunning); without it botRunningOf(status) */
  botRunning?: () => boolean | null;
  meta: () => { lastPostcloseYmd?: string; lastPostcloseSyncYmd?: string };
  setMeta: (p: { lastPostcloseYmd?: string; lastPostcloseSyncYmd?: string }) => void;
  /** pins.src [2026-12-13]: this host's connection the copy was decided on (another one -> not copied) */
  syncToPeer: (pins?: { src?: string; still?: () => string | null }) => Promise<{ ok: boolean; error?: string; count?: number }>;
  /** [2026-11-20] name of the other app running the scheduler on this PC (null = none) */
  blockedBy?: () => string | null;
  /** [2026-11-20] 운용 시간: the bot runs the NXT sessions too (unknown = true) */
  nxtOn?: () => boolean;
  send: (s: SchedState) => void;
}

const COLLECTOR_EVERY_MS = 5 * 60 * 1000;
const SYNC_RETRY_MS = 10 * 60 * 1000;
/** [2026-12-05] how often the job list is read again after a failed post-close run (waiting for a rerun of that day) */
const SYNC_RECHECK_MS = 5 * 60 * 1000;
const TICK_MS = 60 * 1000;
const errMsg = (e: unknown) => String((e as Error)?.message || e).split('\n')[0];
const hm = (d = new Date()) => `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`;

export function createScheduler(deps: SchedDeps) {
  let timer: NodeJS.Timeout | null = null;
  let busy = false;
  let lastSyncTryAt = 0;
  /** [2026-12-05] the failed run already reported (day / run id) and when the job list was last read for the copy */
  let failedRunNoted = '';
  let lastSyncCheckAt = 0;
  /** [2026-12-05] day + missing codes of the last collector restart - the same set again is not restarted again
   *  (Codex 40th re-review) one per place: a restart at another place in between does not forget this place's */
  const lastRestartKey = new Map<string, string>();
  let state: SchedState = { enabled: false };
  const push = (p: Partial<SchedState>) => {
    state = { ...state, ...p };
    deps.send(state);
  };

  async function tick(): Promise<void> {
    if (busy) return;
    if (!deps.active()) {
      const other = deps.blockedBy?.() || null;
      const note = other ? `${hm()} 스케줄러 대기 - 이 PC의 ${other} 가 실행 중 (틱 수집기 / 장 마감 작업 / 감시목록 복사는 그 앱이 맡음)` : undefined;
      if (state.enabled || (note && state.lastCollectorMsg?.slice(6) !== note.slice(6))) push({ enabled: false, ...(note ? { lastCollectorMsg: note } : {}) });
      return;
    }
    busy = true;
    try {
      if (!state.enabled) push({ enabled: true });
      const s = deps.settings();
      const now = new Date();
      const role = deps.status()?.host?.role;
      // (Codex 35th re-review) a status read over another connection (local root changed, not read again yet) decides nothing here
      const here = deps.client().sessionId();
      const statusHere = !deps.statusSid || deps.statusSid() === here;
      const nxtOn = deps.nxtOn ? deps.nxtOn() : true;
      if (s.autoCollector && collectorWindow(now, nxtOn) && (!state.lastCollectorAt || Date.now() - state.lastCollectorAt >= COLLECTOR_EVERY_MS)) {
        // (Codex 36th re-review) waiting for this connection's status is not a check: the next tick (1 min) looks again
        if (statusHere) state.lastCollectorAt = Date.now();
        // only on a host that is explicitly primary (set by an r003 start through the cross-host guard): a PC without a role
        // file counts as primary for r016, and a g011 here while the Pi still collects would fight over the KIS websocket
        if (!statusHere) {
          push({ lastCollectorMsg: `${hm()} 틱 수집기 대기 - 이 연결의 상태를 아직 읽지 않음 (다음 분에 다시 확인)` });
        } else if (!role?.set || role.role !== 'primary') {
          push({ lastCollectorMsg: `${hm()} 틱 수집기 대기 - 이 PC가 명시적 primary 가 아님 (제어 탭 [실행] 시 라즈베리파이를 standby, 이 PC를 primary 로 정함)` });
        } else if (deps.active()) {
          try {
            // a running g011 that misses watch codes (list changed after its start) is restarted with the current list
            const coll = deps.status()?.collector;
            const missing = coll?.running ? coll.missing || [] : [];
            const sid = here;
            // (Codex 39th re-review) the place, not the connection: a reconnect to the same paths / target does not restart again
            // for the same missing set
            const place = deps.client().placeId();
            const missKey = missing.length ? `${localYmd(now)} ${[...missing].sort().join(',')}` : '';
            if (!missKey) lastRestartKey.delete(place);
            if (missKey && missKey === lastRestartKey.get(place)) {
              push({ lastCollectorMsg: `${hm()} 틱 수집기 실행 중 - 구독 누락 ${missing.length}종목은 재시작 뒤에도 그대로라 다시 시작하지 않음 (${missing.join(', ')})` });
            } else if (missing.length) {
              const r = await deps.client().run<{ restarted?: boolean; pid?: number; window?: string }>(['collector', 'restart'], { timeoutMs: 60000, pin: sid });
              // (Codex 32nd / 33rd re-review) only a collector really started again counts (refused / failed / an old one that did
              // not exit in time -> tried again next time)
              if (r.ok && r.data?.restarted === true) lastRestartKey.set(place, missKey);
              // (Codex 34th re-review) an ok answer without restarted is no restart: its note / window is shown
              const rd = r.data as { restarted?: boolean; pid?: number; window?: string; note?: string } | null;
              push({
                lastCollectorMsg: !r.ok
                  ? `${hm()} 틱 수집기 재시작 실패: ${r.error}`
                  : rd?.restarted
                    ? `${hm()} 틱 수집기 재시작 - 구독 누락 ${missing.length}종목 (${missing.join(', ')}) -> pid ${rd.pid}`
                    : `${hm()} 틱 수집기 재시작 안 됨 - ${rd?.note || (rd?.window ? `다시 시작 안 함: ${rd.window}` : '서버가 재시작하지 않았습니다')} (다음 확인 때 다시 시도)`,
              });
            } else {
              const r = await deps.client().run<{ already_running?: boolean; started?: boolean; pid?: number }>(['collector', 'start'], { pin: here });
              const d = r.data;
              push({
                lastCollectorMsg: r.ok ? `${hm()} ${d?.started ? `틱 수집기 시작 (pid ${d.pid})` : '틱 수집기 실행 중'}` : `${hm()} 틱 수집기: ${r.error}`,
              });
            }
          } catch (e) {
            push({ lastCollectorMsg: `${hm()} 틱 수집기: ${errMsg(e)}` });
          }
        }
      }
      const meta = deps.meta();
      const today = localYmd(now);
      if (s.autoPostclose && deps.active() && postcloseDue(now, postcloseAt(s, nxtOn), meta.lastPostcloseYmd)) {
        // (Codex 36th re-review) read again here: the collector command above may have waited across a reconnect / clear
        const hereP = deps.client().sessionId();
        // (Codex 37th re-review) another connection than at the tick's start: its time / options were judged for the old one -
        // the next tick decides again with the new connection's status and settings
        const statusHereP = hereP === here && (!deps.statusSid || deps.statusSid() === hereP);
        if (!statusHereP) {
          push({ lastPostcloseMsg: `${hm()} 장 마감 작업 대기 - 이 연결의 상태를 아직 읽지 않음 (다음 분에 다시 확인)` });
        } else if ((deps.botRunning ? deps.botRunning() : botRunningOf({ status: deps.status() })) === true) {
          push({ lastPostcloseMsg: `${hm()} 장 마감 작업 대기 - r003 실행 중 (종료 후 시작)` });
        } else {
          const args = ['job', 'start', 'postclose', '--date', today, '--trading-day-only', '--scheduled', ...(s.postcloseEdgeAi ? ['--edge-ai'] : []), ...(s.postcloseEmail ? ['--email'] : [])];
          const r = await deps.client().run<{ ok: boolean; skipped?: boolean; reason?: string; error?: string }>(args, { timeoutMs: 60000, pin: hereP });
          if (r.ok) {
            deps.setMeta({ lastPostcloseYmd: today });
            push({ lastPostcloseMsg: `${hm()} ${r.data?.skipped ? `장 마감 작업 건너뜀 - ${r.data.reason}` : '장 마감 작업 시작 (데이터 수집(g001) -> 종목 선별(g002) -> 감시목록 반영(r004))'}` });
            if (r.data?.skipped) deps.setMeta({ lastPostcloseSyncYmd: today });
          } else push({ lastPostcloseMsg: `${hm()} 장 마감 작업 시작 실패: ${r.error} (다음 분에 다시 시도)` });
        }
      }
      // the copy belongs to the job's day (meta.lastPostcloseYmd = its --date), not to "today": a job that ends after midnight, or a
      // Pi that is back only after midnight, still gets that day's watchlist
      const jobDay = meta.lastPostcloseYmd;
      // (Codex 39th re-review) the connection changed during this tick (the collector command waited across a reconnect): the
      // copy is decided by the next tick with its settings
      if (
        deps.client().sessionId() === here &&
        deps.settings().syncWatchlistToPeer &&
        deps.active() &&
        jobDay &&
        meta.lastPostcloseSyncYmd !== jobDay &&
        (!lastSyncTryAt || Date.now() - lastSyncTryAt >= SYNC_RETRY_MS) &&
        (!failedRunNoted.startsWith(`${jobDay}/`) || Date.now() - lastSyncCheckAt >= SYNC_RECHECK_MS)
      ) {
        lastSyncCheckAt = Date.now();
        const sid = deps.client().sessionId(); // (Codex 32nd re-review) the connection the job is read on = the copy's source
        const r = await deps.client().run<JobList>(['job', 'list']);
        // (Codex 40th re-review) + the copy still switched on (it may be turned off while the job list is read)
        const copyOff = () => (deps.settings().syncWatchlistToPeer ? null : '감시목록 자동 복사가 꺼져 보내지 않았습니다.');
        const still = () => deps.active() && deps.client().sessionId() === sid && !copyOff();
        const last = r.data?.jobs.find((j) => j.name === 'postclose')?.last;
        const finished = last && last.args?.date === jobDay && last.state !== 'running';
        if (finished && still()) {
          if (last.state === 'done' || last.state === 'done_with_errors') {
            lastSyncTryAt = Date.now();
            const sr = await deps.syncToPeer({ src: sid, still: copyOff });
            // done only once the Pi has it - a Pi that is off / a dropped link is retried every 10 min (also after an app restart)
            if (sr.ok) deps.setMeta({ lastPostcloseSyncYmd: jobDay });
            push({
              lastSyncMsg: `${hm()} ${sr.ok ? `라즈베리파이로 감시목록 ${sr.count}종목 보냄` : `라즈베리파이 감시목록 보내기 실패: ${sr.error} (10분 뒤 다시 시도)`}`,
            });
          } else {
            // [2026-12-05] not closed for the day: a rerun of the same day that ends done still sends the list
            const runKey = `${jobDay}/${last.run_id || last.started_at}`;
            if (failedRunNoted !== runKey) {
              failedRunNoted = runKey;
              push({ lastSyncMsg: `${hm()} 장 마감 작업이 ${last.state} - 감시목록을 보내지 않았습니다 (같은 날짜로 다시 실행해 끝나면 보냄)` });
            }
          }
        }
      }
    } catch (e) {
      push({ lastPostcloseMsg: `${hm()} 스케줄러 오류: ${errMsg(e)}` });
    } finally {
      busy = false;
    }
  }

  return {
    start(): void {
      if (timer) return;
      timer = setInterval(() => void tick(), TICK_MS);
      setTimeout(() => void tick(), 3000);
    },
    stop(): void {
      if (timer) clearInterval(timer);
      timer = null;
      push({ enabled: false });
    },
    state: () => state,
    tick,
  };
}
