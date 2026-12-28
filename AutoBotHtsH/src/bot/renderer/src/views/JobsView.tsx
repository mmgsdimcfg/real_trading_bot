/*
 * Update log
 * - [2026-12-13] type=fix - (Codex 14th re-review) the bot running / stopped / not known from botRunningOf (shared/strategy): a status
 *   without its running field beside reported running values is the running bot's, as the cards / the summary (was !!status.running)
 * - [2026-12-07] type=feat - (user) sum row on top of the last run's step table: steps, count per state, steps with rc != 0,
 *   summed step time (the run's wall time in the 명령 cell and the tooltip)
 * - [2026-12-07] type=feat - (user 2026-12-07: 원본은 최근 120거래일 유지, 그 이전은 압축) jobs 원본 데이터 압축 (r021 archive / g063) and
 *   압축 해제 (r021 unarchive --since --date): the archive card shows the keep window and how many old days it would pack, the restore
 *   card a range (default = the archived days) and how many archived days it holds; Edge AI note: 검증 = 최근 120일
 * - [2026-12-06] type=feat - Edge AI 재학습: first step exit_search (g062 청산값 탐색 - the exits are learned, not set by hand)
 * - [2026-12-06] type=fix - Edge AI 재학습: no date picker (the job takes no date - g013 builds every day not built yet,
 *   g014 validates on the whole dataset and trains the model on the last 60 trading days); a note says so instead.
 * - [2026-12-06] type=feat - 미수집일 수집: "Edge AI 종목만" chip (r021 --edge-only: the day's and the next day's Edge AI codes,
 *   about 300 of 3260, no daily history); the preview follows the chip; days collected that way are marked "(Edge AI만)".
 * - [2026-12-06] type=fix - 미수집일 수집 preview: a day with the collected marker but failed symbols (r021 missing.incomplete) is
 *   listed as "(N종목 실패)"; the backfill goes on after a failed day (r021).
 * - [2026-11-10] type=feat - 데이터 작업 tab (r016 `job` -> live_trading/r021_jobs.py on the connected host): post-close pipeline
 *   (collect -> daily history -> watchlist selection [-> Edge AI]) and each step alone, with the target date (default today),
 *   workers, start / stop, the last run's steps (rc, times) and a log tail refreshed while it runs. Only one job runs at a time
 *   (r021 lock); jobs are detached and keep running when the app closes. The scheduler line shows the local-mode automation
 *   (tick collector / post-close / watchlist copy to the Raspberry Pi)
 * - [2026-11-10] type=feat - New layout: section title + muted subtitle, job name with its script code in a muted monospace,
 *   state as a dot + text, durations as m:ss, step commands shortened to the script code ("g001 --date ..." - full command in the
 *   tooltip), date / workers inputs with placeholders and 시작 / 정지 on the right; the date and step start time moved to tooltips
 * - [2026-11-10] type=feat - 기준일 is a date field (components/DatePicker): a click opens a small calendar, future days cannot be
 *   picked; the job still receives YYYYMMDD
 * - [2026-11-11] type=feat - "감시목록(r004) 갱신" checkbox (r021 --keep-watchlist when off) - replaced the same day, see below
 * - [2026-11-11] type=feat - Scan-only flow (job data: what the date folder holds, picks list, apply checkbox) - replaced the same
 *   day by the step model below
 * - [2026-11-11] type=refactor - Pipeline steps: the 장 마감 파이프라인 card is the one place for ① 데이터 수집 (g001 + g025) ② 종목 선별
 *   (g002) ③ r004 감시목록 반영 - each a checkbox, combined freely (1+2+3, 2+3, 3; r021 --no-collect / --no-scan / --no-apply).
 *   Defaults follow the date folder (r016 job data): ① off when the date is already collected, ② on, ③ on for today only. A step
 *   whose input is missing (② without collected data, ③ without a picks file) is refused with the reason and 시작 is disabled.
 *   The picks of the date are listed under the form (name + code) with whether r004 already holds them. The separate collect /
 *   history / scan rows left the job table (still r021 jobs for the CLI); Edge AI 재학습 and 유니버스 갱신 stay
 * - [2026-11-11] type=fix - Codex review: a collect / history / scan job started from the CLI stays in the table while it runs (stop / log)
 * - [2026-11-11] type=fix - Codex review: a skipped apply step (no picks of this run - r021 state note) is shown as 건너뜀 with its
 *   reason; after an applied run while r003 runs, a line says the new list needs an r003 restart (link to the control tab)
 * - [2026-11-11] type=feat - "선별 결과 메일" checkbox on the pipeline card (r021 --email -> g002 --notify-email: picks in the body,
 *   report files attached); only with step ②, off by default; the plan line and the last-run line show it, the automation line
 *   shows settings.postcloseEmail
 * - [2026-11-11] type=feat - The last-run line says 자동 실행 (스케줄러) / 수동 실행 (state args.scheduled, r021 --scheduled) and that
 *   the step checkboxes above apply to the next manual start only - a scheduled run with Edge AI under an unchecked
 *   "Edge AI 포함" box looked like a bug
 * - [2026-11-17] type=feat - The 기준일 calendar marks the dates that already hold data (r016 `job dates`): bold + dot = collected,
 *   accent dot = picks too, muted dot = files without the collected marker. Loaded with the tab, again when the pipeline run ends
 * - [2026-11-18] type=feat - New pipeline step hi52 (r021: g042 HI52 swing signal log + report after the daily history, no orders):
 *   step label "HI52 기록", ① 수집 now reads 수집 → 이력 → HI52 기록 (it follows the collect checkbox)
 * - [2026-11-18] type=perf - Job list, job log, calendar marks and date info: the last answers (dataCache) are shown at once when
 *   the tab is opened again, then refreshed; a failed date-info read keeps the last good answer
 * - [2026-11-19] type=feat - A 선별 결과 chip opens the chart tab on that symbol (store openChart); not while the pipeline runs (the
 *   list may still change)
 * - [2026-11-19] type=fix - Pipeline texts use the checkbox names, the script code in brackets after the name: ① 데이터 수집(g001)
 *   → ② 종목 선별(g002) → ③ 감시목록 반영(r004) (checkboxes, subtitle, plan / refusal line, step labels of the last run, r021 job
 *   title); the ① tooltip says it also runs 일봉 이력(g025) and HI52 신호 기록(g042). splitTitle splits at the first " (" so a title
 *   whose bracket holds bracketed steps keeps them
 * - [2026-11-19] type=feat - New pipeline step picklog (r021: g047 pick forward log after the scan, no orders): step label
 *   "선정 성과 기록(g047)", mentioned in the subtitle and the ② tooltip (it follows the scan checkbox)
 * - [2026-11-20] type=feat - 자동 실행 lines follow 운용 시간 (collector window, post-close time of the mode)
 * - [2026-11-21] type=feat - New pipeline step gh52 (r021: g048 George-Hwang 52-week-high monthly forward log, no orders) after
 *   hi52: label '52주 고점 기록(g048)'; the ① tooltip and the postclose hint mention it
 * - [2026-11-21] type=feat - New pipeline step hi52acct (r021: g049 HI52 swing paper account + random benchmark account, no
 *   orders): label 'HI52 모의계좌(g049)'; the ① tooltip and the postclose hint mention it
 * - [2026-11-27] type=feat - New pipeline step vwaplog (r021: g055 "plunge, VWAP reclaimed and held" forward log, no orders) after
 *   hi52acct: label 'VWAP 재돌파 기록(g055)'; the ① tooltip and the postclose hint mention it
 * - [2026-12-16] type=feat - New pipeline step edgesplit (r021: g070 Edge AI paper buys with the split take-profit / stop beside
 *   the paper's 6 / 3.5, report only, no orders) after vwaplog: label "Edge AI 분할 청산 비교(g070)"
 * - [2026-11-28] type=feat - New pipeline step s1log (r021: g061 shadow log of the g002 simple profile s1 after picklog, no
 *   picks file / r004 / order change): label '선정 병행 기록(g061)' (the profile that is not live: v0 since s1 became the
 *   g002 default on 2026-11-28)
 * - [2026-12-01] type=fix - (user 2026-12-01) the postclose hint and the ② tooltip name 선정 병행 기록(g061) too (it runs with ②)
 * - [2026-11-22] type=feat - "선별 결과 메일" texts say the picks also go to KakaoTalk (g002 sends code + name through g007 when the
 *   host has ~/.kakao; checkbox label / tooltip, plan line, last-run line, automation line). The log box follows its last line
 *   while a job writes (not while the user has scrolled up to read)
 * - [2026-12-05] type=feat - 미수집일 수집 (user 2026-12-05, r021 backfill): a job of its own next to the post-close pipeline -
 *   시작일 ~ 종료일 (default: the oldest saved date ~ yesterday) and 일수 (empty = all); r016 `job missing` lists the uncollected
 *   trading days of the range, and the job runs 데이터 수집(g001) + 일봉 이력(g025) for them from the most recent day back. No scan,
 *   r004 or forward logs. The step table shows each step's day, the last-run line the range and the days done
 * - [2026-12-05] type=style - (user 2026-12-05) Split layout: the job list on the left (state dot + name, last start and time
 *   under it) with the 자동 실행 summary under the list; the selected job on the right. Short description (the long one is the
 *   tooltip), date / workers / 정지 / 시작 on one line, the pipeline steps as toggle chips ① → ② → ③ (+ Edge AI, + 메일·카톡)
 *   instead of checkboxes, and while the job runs a progress line + bar of the running step read from the last "[i/n]" log line.
 *   The log box is shorter. One column in a narrow window
 */

import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { useStore } from '../store';
import { staysHere, syncCode } from '../showCode';
import { peek, put } from '../dataCache';
import { DatePicker, type DayMark } from '../components/DatePicker';
import { botRunningOf } from '../../../shared/strategy';
import { JOB_STATE_LABEL, localYmd, nxtSessionOn, postcloseAt, type JobDataInfo, type JobList, type JobLog, type JobMissingInfo, type JobRun } from '../../../shared/control';
import { ColGrip, ColGroup, ColTr, colTable, useColWidths } from '../components/useColWidths';

const isoShow = (s: string | null | undefined) => (s ? s.replace('T', ' ').slice(5, 16) : '-');
const num = (n: number) => n.toLocaleString('ko-KR');
/** elapsed time as m:ss (h:mm:ss from one hour) */
const dur = (a: string | null | undefined, b: string | null | undefined) => {
  if (!a) return '';
  const t = (b ? Date.parse(b) : Date.now()) - Date.parse(a);
  if (!Number.isFinite(t) || t < 0) return '';
  const sec = Math.floor(t / 1000);
  const h = Math.floor(sec / 3600);
  const m = Math.floor((sec % 3600) / 60);
  const ss = String(sec % 60).padStart(2, '0');
  return h ? `${h}:${String(m).padStart(2, '0')}:${ss}` : `${m}:${ss}`;
};
/** "데이터 수집 (g001)" -> ["데이터 수집", "g001"] - the script codes are shown in a muted monospace after the name;
 *  "장 마감 파이프라인 (데이터 수집(g001) -> …)" -> split at the first " (" */
const splitTitle = (t: string): [string, string] => {
  const m = /^(.*?)\s+\((.+)\)\s*$/.exec(t);
  if (!m) return [t, ''];
  // only script codes ("g001", "g013/g014/g024", "g002 -> r004") - a step list like "(수집 -> 이력 -> 선별)" is dropped
  return [m[1], /[a-z]\d{3}/i.test(m[2]) ? m[2] : ''];
};
/** short state words for this view ("완료 (일부 실패)" -> "일부 실패") */
const stateText = (st: string) => (st === 'done_with_errors' ? '일부 실패' : JOB_STATE_LABEL[st] || st);
/** step command without the folder and the long script name: "g001_data_collect_symbols_daily.py --date 1" -> "g001 --date 1" */
const shortCmd = (argv: string[]) => {
  const [script = '', ...args] = argv;
  const base = script.split(/[\\/]/).pop() || '';
  const code = /^([a-z]\d{3})_.*\.py$/i.exec(base);
  return [code ? code[1] : base, ...args].join(' ');
};

/** jobs shown in the table, in this order - collect / history / scan are steps of the pipeline card now (r021 keeps them for the CLI) */
const VISIBLE_JOBS = ['postclose', 'backfill', 'edge_ai', 'universe', 'archive', 'unarchive'];
/** [2026-12-07] server r001 DATA_KEEP_DAYS: data days kept as they are (older ones are packed by the archive job) */
const KEEP_DAYS = 120;
/** YYYYMMDD `n` days before today */
const daysAgo = (n: number) => {
  const d = new Date();
  d.setDate(d.getDate() - n);
  return localYmd(d);
};
const md = (ymd: string) => `${ymd.slice(4, 6)}/${ymd.slice(6, 8)}`;
/** [2026-12-05] backfill default start: the oldest saved date folder, else 60 days back */
const oldestMark = (m: Record<string, unknown> | undefined) => {
  const keys = Object.keys(m || {}).sort();
  return keys[0] || daysAgo(60);
};

const DESC: Record<string, string> = {
  postclose: '기준일을 고르고 실행할 단계를 체크 · ① 데이터 수집(g001) - 분봉·일봉 + 일봉 이력(g025) + HI52 신호 기록(g042) + 52주 고점 기록(g048) + HI52 모의계좌(g049) + VWAP 재돌파 기록(g055) → ② 종목 선별(g002) + 선정 성과 기록(g047) + 선정 병행 기록(g061) → ③ 감시목록 반영(r004) · 앞 단계를 끄면 그 산출물이 이미 있어야 합니다',
  edge_ai: 'Edge AI 청산값 탐색(익절 / 손절 / 보유 시간을 검증으로 선택) → 데이터셋 생성 → 학습 → 점검 · CPU 많이 씀 · 날짜 선택 없음: 데이터셋은 아직 만들지 않은 날짜 전부, 검증은 최근 120 데이터일, 배포 모델은 최근 60거래일로 학습',
  archive: `최근 ${KEEP_DAYS} 데이터일(수집된 날짜)은 그대로 두고 그 이전 날짜 폴더의 종목 파일(10초봉 · 일봉)을 날짜마다 압축 파일 하나로 (약 13배 작아짐) · 수집 표시 · 선별 결과 등 작은 파일은 그대로라 달력과 미수집일 수집에는 수집된 날로 보임 · 압축된 날은 백테스트(g003 등)와 Edge AI 데이터셋 생성에서 빠짐 - 필요하면 압축 해제 · 실행 중인 수집(g001)과 오늘은 건드리지 않음`,
  unarchive: '기간 안의 압축된 날짜를 원본 파일로 되돌림 (백테스트 · 데이터셋 재생성용) · 보존 기간 밖의 날은 다음 압축 실행 때 다시 압축됨',
  universe: '수집 대상 종목 목록(g004) 갱신 · 신규상장/상장폐지/위험종목',
  backfill: '기간 안의 미수집 거래일(주말·휴장일·오늘 제외)을 최근 날짜부터 이전 날짜로 연속 수집 · 날짜마다 데이터 수집(g001) + 일봉 이력(g025) · 종목 선별·감시목록·전진 기록은 하지 않음 · KIS API 전 종목, 하루치도 오래 걸림 (약 40분) · "Edge AI 종목만"을 켜면 Edge AI 재학습에 쓰는 종목만 받음 (하루 약 300종목, 3~4분, 일봉 이력 제외)',
  collect: '분봉·일봉 데이터 수집 · KIS API 전 종목 (오래 걸림)',
  history: '종목별 일봉 이력 갱신 · 차트 일/주/월봉',
  scan: '수집된 데이터로 종목 선별(g002) 후 감시목록 반영(r004)',
};

/** [2026-12-05] one-line description under the job name (DESC is its tooltip) */
const DESC_SHORT: Record<string, string> = {
  postclose: '① 수집 → ② 선별 → ③ 감시목록 반영 · 앞 단계를 끄면 그 산출물이 이미 있어야 합니다',
  backfill: '미수집 거래일을 최근 날짜부터 수집(g001 + g025) · 선별·감시목록은 바꾸지 않음',
  archive: `최근 ${KEEP_DAYS} 데이터일은 그대로, 그 이전 날짜의 원본(10초봉 · 일봉)을 날짜마다 압축`,
  unarchive: '압축된 날짜를 원본 파일로 되돌림 (백테스트 · 데이터셋 재생성용)',
};

/** [2026-12-05] the last "[i/n]" of the log -> progress of the running step */
const logProgress = (lines: string[] | undefined): { i: number; n: number } | null => {
  if (!lines) return null;
  for (let k = lines.length - 1; k >= 0; k--) {
    const m = /\[(\d+)\/(\d+)\]/.exec(lines[k]);
    if (m && Number(m[2]) > 0) return { i: Number(m[1]), n: Number(m[2]) };
  }
  return null;
};

/** dot kind of a job state (left list) */
const dotKind = (st: string | undefined) => (st === 'running' ? 'run' : st === 'done' ? 'ok' : st === 'failed' || st === 'done_with_errors' ? 'fail' : 'none');

const STEP_LABEL: Record<string, string> = { collect: '데이터 수집(g001)', history: '일봉 이력(g025)', hi52: 'HI52 기록(g042)', gh52: '52주 고점 기록(g048)', hi52acct: 'HI52 모의계좌(g049)', vwaplog: 'VWAP 재돌파 기록(g055)', edgesplit: 'Edge AI 분할 청산 비교(g070)', scan: '종목 선별(g002)', picklog: '선정 성과 기록(g047)', s1log: '선정 병행 기록(g061)', apply: '감시목록 반영(r004)', tickfill: '빈 틱 채우기(g075)', exit_search: 'Edge AI 청산값 탐색(g062)', edge_dataset: 'Edge AI 데이터셋(g013)', edge_train: 'Edge AI 학습(g014)', edge_check: 'Edge AI 점검(g024)', trade_dataset: 'Edge AI 매매 모델 데이터셋(g013)', trade_train: 'Edge AI 매매 모델 학습(g014)', universe: '유니버스(g010)', edge_codes: 'Edge AI 대상 종목(g013)', collect_codes: 'Edge AI 종목 수집(g001)', archive: '원본 압축(g063)', unarchive: '압축 해제(g063)' };

/** state as a dot + text (.st), colored by kind */
function stateClass(st: string | undefined) {
  if (st === 'running') return 'st st-run';
  if (st === 'done') return 'st st-ok';
  if (st === 'failed' || st === 'done_with_errors') return 'st st-fail';
  return 'st st-none';
}

type StepKey = 'collect' | 'scan' | 'apply';

export function JobsView() {
  const jobStepCols = useColWidths('autoboth.cols.jobStepCols', 5);   // [2026-12-08] (user) move / resize columns
  const nxtOn = useStore((s) => nxtSessionOn(s.control.nxt));
  const connected = useStore((s) => s.status.conn === 'connected');
  const local = useStore((s) => s.status.mode === 'local');
  const sched = useStore((s) => s.sched);
  const settings = useStore((s) => s.settings);
  const setTab = useStore((s) => s.setTab);
  const openChart = useStore((s) => s.openChart);
  const r003Running = useStore((s) => botRunningOf(s.control) === true);
  // [2026-11-18] last answers (dataCache) are shown at once when the tab is opened again, then refreshed
  const [list, setList] = useState<JobList | null>(() => peek<JobList>('jobs:list') || null);
  const [err, setErr] = useState('');
  const [sel, setSel] = useState('postclose');
  const [date, setDate] = useState(localYmd());
  const [workers, setWorkers] = useState('');
  const [edgeAi, setEdgeAi] = useState(false);
  const [email, setEmail] = useState(false);
  const [log, setLog] = useState<JobLog | null>(() => peek<JobLog>('jobs:log/postclose') || null);
  const [msg, setMsg] = useState('');
  const [busy, setBusy] = useState(false);
  const isToday = date === localYmd();
  const pipeline = sel === 'postclose';
  const backfill = sel === 'backfill';
  const archiveJob = sel === 'archive' || sel === 'unarchive';

  /** what the date folder holds (r016 job data) - drives the step defaults and the refusals */
  const [info, setInfo] = useState<JobDataInfo | null>(() => peek<JobDataInfo>(`jobs:data/${localYmd()}`) || null);
  const infoOk = info && info.date === date ? info : null;
  /** the user's step choices; a step not chosen follows its default (reset when the date changes) */
  const [choice, setChoice] = useState<Partial<Record<StepKey, boolean>>>({});
  useEffect(() => setChoice({}), [date]);
  const step: Record<StepKey, boolean> = {
    collect: choice.collect ?? !infoOk?.collected,
    scan: choice.scan ?? true,
    apply: choice.apply ?? isToday,
  };
  const choose = (k: StepKey, v: boolean) => setChoice((c) => ({ ...c, [k]: v }));
  /** [2026-11-17] dates that already hold data (r016 job dates) -> calendar marks */
  const [dateMarks, setDateMarks] = useState<Record<string, DayMark> | undefined>(() => peek<Record<string, DayMark>>('jobs:dates'));
  /** [2026-12-05] 미수집일 수집: range (since ~ until), how many days (empty = all), the uncollected days of the range */
  const yesterday = daysAgo(1);
  const [bfSince, setBfSince] = useState<string | null>(null); // null = follows the oldest saved date
  const since = bfSince ?? oldestMark(dateMarks);
  const [bfUntil, setBfUntil] = useState(yesterday);
  const [bfDays, setBfDays] = useState('');
  const [missing, setMissing] = useState<JobMissingInfo | null>(null);
  /** [2026-12-06] Edge AI codes only (r021 --edge-only) - the preview below is asked with the same switch */
  const [bfEdge, setBfEdge] = useState(false);
  const [missingEdge, setMissingEdge] = useState(false);
  const missingOk = missing && missingEdge === bfEdge && missing.since === since && missing.until === (bfUntil < yesterday ? bfUntil : yesterday) ? missing : null;
  const bfCount = Math.max(0, Math.floor(Number(bfDays)) || 0);
  const bfDates = missingOk ? (bfCount ? missingOk.dates.slice(0, bfCount) : missingOk.dates) : [];
  /** [2026-12-07] archive / unarchive: the data days (folders with stock files or an archive) and the archived ones, oldest first */
  const [dataDays, setDataDays] = useState<{ all: string[]; archived: string[] } | null>(() => peek<{ all: string[]; archived: string[] }>('jobs:datadays') || null);
  const [uaSince, setUaSince] = useState<string | null>(null);
  const [uaUntil, setUaUntil] = useState<string | null>(null);
  const uaFrom = uaSince ?? dataDays?.archived[0] ?? daysAgo(200);
  const uaTo = uaUntil ?? dataDays?.archived[dataDays.archived.length - 1] ?? yesterday;
  const uaDays = (dataDays?.archived || []).filter((d) => uaFrom <= d && d <= uaTo);
  /** days the archive job would pack now (the server decides again at start: the same rule) */
  const toPack = dataDays ? dataDays.all.slice(0, Math.max(0, dataDays.all.length - KEEP_DAYS)).filter((d) => !dataDays.archived.includes(d)) : [];

  // log box: stays on the last line as lines arrive; scrolling up to read stops that until the box is back at the end
  const logBox = useRef<HTMLDivElement>(null);
  const logStick = useRef(true);
  useEffect(() => {
    logStick.current = true;
  }, [sel]);
  useLayoutEffect(() => {
    const el = logBox.current;
    if (el && logStick.current) el.scrollTop = el.scrollHeight;
  }, [log, sel]);

  const running = list?.running?.name || null;
  const selRow = useMemo(() => list?.jobs.find((j) => j.name === sel), [list, sel]);
  const last: JobRun | null = selRow?.last || null;

  const load = async () => {
    const r = await window.api.ctlJobs();
    if (r.ok && r.data) {
      setList(put('jobs:list', r.data));
      setErr('');
    } else setErr(r.error || '작업 목록을 읽지 못했습니다');
  };
  const loadLog = async (name = sel) => {
    const kept = peek<JobLog>(`jobs:log/${name}`);
    if (kept) setLog(kept);
    const r = await window.api.ctlJobLog(name, 300);
    if (r.ok && r.data) setLog(put(`jobs:log/${name}`, r.data));
  };
  const loadDates = async () => {
    const r = await window.api.ctlJobDates();
    if (!r.ok || !r.data?.ok) return; // keep the last marks (an older server has no `job dates` - the calendar stays plain)
    const m: Record<string, DayMark> = {};
    for (const row of r.data.dates) {
      if (row.collected) m[row.date] = row.picks ? 'picks' : 'data';
      else if (row.scannable || row.picks) m[row.date] = 'partial';
    }
    setDateMarks(put('jobs:dates', m));
    // [2026-12-07] data days = a folder with 10-second files or an archive (a weekend folder with only today_buys.txt is not one)
    const rows = [...r.data.dates].sort((a, b) => a.date.localeCompare(b.date));
    setDataDays(put('jobs:datadays', { all: rows.filter((x) => x.scannable || x.archived).map((x) => x.date), archived: rows.filter((x) => x.archived).map((x) => x.date) }));
  };
  const loadMissing = async () => {
    if (!/^\d{8}$/.test(since) || !/^\d{8}$/.test(bfUntil) || since > bfUntil) return setMissing(null);
    const edge = bfEdge;
    const r = await window.api.ctlJobMissing(since, bfUntil, edge);
    setMissingEdge(edge);
    if (r.ok && r.data) setMissing(r.data);
    else setMissing({ ok: false, since, until: bfUntil, dates: [], partial: [], error: r.error || '확인 실패' });
  };
  const loadInfo = async (d = date) => {
    if (!/^\d{8}$/.test(d)) return;
    const kept = peek<JobDataInfo>(`jobs:data/${d}`);
    if (kept) setInfo(kept);
    const r = await window.api.ctlJobData(d);
    if (r.ok && r.data) setInfo(put(`jobs:data/${d}`, r.data));
    else if (kept) return; // keep the last good answer
    else setInfo({ ok: false, date: d, dir: '', exists: false, scannable: false, collected: false, collected_count: 0, files_10s: 0, files_daily: 0, data_mtime: null, picks: null, picks_file: '', picks_mtime: null, scan_log_mtime: null, generated_at: '', error: r.error || '확인 실패' });
  };

  // job list: every 5 s on this PC, 20 s on the Raspberry Pi (each call starts Python there); log while the selected job runs
  useEffect(() => {
    if (!connected) return;
    void load();
    const t = setInterval(() => void load(), local ? 5000 : 20000);
    return () => clearInterval(t);
  }, [connected, local]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    if (!connected) return;
    void loadLog(sel);
    if (running !== sel) return;
    const t = setInterval(() => void loadLog(sel), local ? 3000 : 15000);
    return () => clearInterval(t);
  }, [connected, sel, running, local]); // eslint-disable-line react-hooks/exhaustive-deps
  // date folder info: on the pipeline card, again when the date changes and when the pipeline's run ends
  useEffect(() => {
    if (!connected || !pipeline) return;
    void loadInfo(date);
  }, [connected, pipeline, date, last?.finished_at, last?.state]); // eslint-disable-line react-hooks/exhaustive-deps
  // [2026-11-17] saved dates for the calendar: with the pipeline / backfill card and again when a run ends (a new date may be collected)
  useEffect(() => {
    if (!connected || !(pipeline || backfill || archiveJob)) return;
    void loadDates();
  }, [connected, pipeline, backfill, archiveJob, last?.finished_at]); // eslint-disable-line react-hooks/exhaustive-deps
  // [2026-12-05] uncollected days of the backfill range: when the range changes and when a run ends
  useEffect(() => {
    if (!connected || !backfill) return;
    void loadMissing();
  }, [connected, backfill, since, bfUntil, bfEdge, last?.finished_at]); // eslint-disable-line react-hooks/exhaustive-deps

  // ---- pipeline checks (the server refuses the same cases; here they disable 시작 with the reason) ----
  const chosen = pipeline ? (['collect', 'scan', 'apply'] as StepKey[]).filter((k) => step[k]) : [];
  let problem = '';
  if (pipeline) {
    if (!chosen.length) problem = '실행할 단계를 하나 이상 체크하세요';
    else if (step.scan && !step.collect && infoOk && !infoOk.scannable) problem = `${date} 수집 데이터가 없습니다 - ① 데이터 수집(g001)을 켜세요`;
    else if (step.apply && !step.scan && infoOk && !infoOk.picks) problem = `${date} 선별 결과가 없습니다 - ② 종목 선별(g002)을 켜세요`;
  } else if (backfill) {
    if (since > bfUntil) problem = '시작일이 종료일보다 늦습니다';
    else if (missing && !missing.ok) problem = `미수집일 확인 실패: ${missing.error || ''}`;
    else if (missingOk && !missingOk.dates.length) problem = `${md(since)} ~ ${md(missingOk.until || bfUntil)} 사이에 미수집 거래일이 없습니다`;
  } else if (sel === 'unarchive') {
    if (uaFrom > uaTo) problem = '시작일이 종료일보다 늦습니다';
    else if (dataDays && !uaDays.length) problem = dataDays.archived.length ? '기간 안에 압축된 날짜가 없습니다' : '압축된 날짜가 없습니다';
  }
  const planText = chosen.length
    ? chosen.map((k) => ({ collect: '데이터 수집(g001)', scan: step.scan && email ? '종목 선별(g002) + 메일 · 카카오톡 전송' : '종목 선별(g002)', apply: '감시목록 반영(r004)' })[k]).join(' → ') + (edgeAi ? ' → Edge AI 재학습' : '')
    : '';

  const start = async () => {
    if (!/^\d{8}$/.test(backfill ? bfUntil : sel === 'unarchive' ? uaTo : date)) return setMsg('날짜는 YYYYMMDD');
    if (problem) return setMsg(problem);
    setBusy(true);
    setMsg('시작 중…');
    const r = await window.api.ctlJobStart(sel, {
      // [2026-12-06] edge_ai takes no date (recorded only); [2026-12-07] archive neither, unarchive = the range end
      date: backfill ? bfUntil : sel === 'unarchive' ? uaTo : sel === 'edge_ai' || sel === 'archive' ? localYmd() : date,
      workers: Number(workers) || undefined,
      edgeAi: pipeline && edgeAi,
      ...(pipeline ? { collect: step.collect, scan: step.scan, apply: step.apply, email: step.scan && email } : {}),
      ...(backfill ? { since, days: bfCount || undefined, edgeOnly: bfEdge || undefined } : {}),
      ...(sel === 'unarchive' ? { since: uaFrom } : {}),
    });
    setBusy(false);
    if (r.cancelled) return setMsg('');
    setMsg(r.ok ? '시작했습니다. 앱을 닫아도 작업은 계속됩니다.' : `실패: ${r.error}`);
    await load();
    await loadLog(sel);
  };
  const stop = async () => {
    setBusy(true);
    setMsg('정지 중… (지금 단계의 프로세스를 끝냅니다)');
    const r = await window.api.ctlJobStop(sel);
    setBusy(false);
    setMsg(r.ok ? '정지했습니다.' : `실패: ${r.error}`);
    await load();
  };

  const dataLine = () => {
    if (!infoOk) return <span className="muted">기준일 데이터 확인 중…</span>;
    if (infoOk.error && !infoOk.ok) return <span className="err-text">기준일 데이터 확인 실패: {infoOk.error}</span>;
    if (!infoOk.exists || !infoOk.scannable) return <span className="muted">기준일 {date} 수집 데이터 없음</span>;
    return (
      <span className="muted" title={infoOk.dir}>
        기준일 {date} 데이터 있음 · 10초봉 {num(infoOk.files_10s)}종목 · 일봉 {num(infoOk.files_daily)}
        {infoOk.collected ? ` · 수집 완료 ${num(infoOk.collected_count)}종목` : ' · 수집 완료 표시 없음(중단됨?)'}
        {infoOk.data_mtime ? ` · 마지막 파일 ${isoShow(infoOk.data_mtime)}` : ''}
        {infoOk.picks ? ` · 선별 결과 ${infoOk.picks.length}종목 (${isoShow(infoOk.picks_mtime)})` : ' · 선별 결과 없음'}
      </span>
    );
  };
  /** last run of the pipeline: did it write r004? (older state files: keep_watchlist) */
  const lastApplied = last?.args ? (last.args.apply ?? !last.args.keep_watchlist) : false;

  if (!connected) return <div className="control"><div className="empty">연결되어 있지 않습니다 - 설정/연결 탭에서 연결하세요.</div></div>;

  /** [2026-12-05] progress of the running step (selected job only) */
  const runStep = running === sel ? last?.steps.find((s) => s.state === 'running') : undefined;
  const prog = running === sel ? logProgress(log?.lines) : null;
  const pct = prog ? Math.min(100, Math.round((prog.i / prog.n) * 100)) : 0;
  const stepChips: { k: StepKey; num: string; name: string; code: string; title: string }[] = [
    { k: 'collect', num: '①', name: '데이터 수집', code: 'g001', title: '분봉·일봉 수집(g001) + 일봉 이력 갱신(g025) + HI52 신호 기록(g042, 52주 신고가 스윙 신호, 주문 없음) + 52주 고점 기록(g048, 월말 상위 30% 6개월 보유 전진 기록, 주문 없음) + HI52 모의계좌(g049, 10슬롯 40일 보유 모의 계좌와 무작위 비교 계좌, 주문 없음) + VWAP 재돌파 기록(g055, 급락 후 VWAP 재돌파·30분 유지 전진 기록, 주문 없음) · KIS API 전 종목, 오래 걸림 · 이미 수집된 날짜는 기본으로 꺼짐 (켜면 끝난 종목은 건너뛰고 이어받음)' },
    { k: 'scan', num: '②', name: '종목 선별', code: 'g002', title: '감시 종목 선별(g002) · 기준일 폴더에 선별 파일(_D_picks.txt, 리포트)을 만듭니다 · 이어서 선정 성과 기록(g047: 선정 종목·시장 필터 상태 기록과 1/5/10/20일 성과 리포트, 주문 없음) · 선정 병행 기록(g061: 다른 선별 프로파일이 그날 골랐을 종목을 따로 기록해 나중에 비교, 선별 파일·감시목록·주문 영향 없음) · 감시목록 파일(r004)은 ③이 씁니다' },
    { k: 'apply', num: '③', name: '감시목록 반영', code: 'r004', title: '기준일의 선별 결과를 감시목록 파일(r004)로 저장 · 기존 파일은 watchlist_backup/에 백업 · r003 재시작 후 반영 · 과거 날짜는 기본으로 꺼짐' },
  ];
  const shownJobs = (list?.jobs || [])
    // a hidden job (collect / history / scan from the CLI) stays visible while it runs or is selected, so it can be stopped
    .filter((j) => VISIBLE_JOBS.includes(j.name) || j.name === running || j.name === sel)
    .sort((a, b) => (VISIBLE_JOBS.indexOf(a.name) + 1 || 99) - (VISIBLE_JOBS.indexOf(b.name) + 1 || 99));

  return (
    <div className="control jobs jobs-split">
      <aside className="jobs-side">
        <div className="jobs-side-head">
          <b>데이터 작업</b>
          <span className="muted small">{local ? '이 PC' : '라즈베리파이'} · 한 번에 하나</span>
        </div>
        {err && <p className="err-text small">{err}</p>}
        <div className="job-list">
          {shownJobs.map((j) => {
            const [name] = splitTitle(j.title);
            const kind = dotKind(j.last?.state);
            return (
              <button type="button" key={j.name} className={`job-item${j.name === sel ? ' sel' : ''}`} onClick={() => setSel(j.name)} title={j.title}>
                <span className="job-item-name">
                  <i className={`job-dot ${kind}`} />
                  {name}
                </span>
                <span className="job-item-sub" title={j.last?.args?.date ? `기준일 ${j.last.args.date}` : ''}>
                  {j.last ? (
                    <>
                      {kind === 'run' ? <span className="run-text">실행 중</span> : kind === 'fail' ? <span className="err-text">{stateText(j.last.state)}</span> : isoShow(j.last.started_at)} · {dur(j.last.started_at, j.last.finished_at)}
                    </>
                  ) : (
                    '실행 기록 없음'
                  )}
                </span>
              </button>
            );
          })}
        </div>
        {local && (
          <div className="jobs-auto">
            <div className="jobs-auto-head">자동 실행</div>
            <div className="jobs-auto-row" title={sched?.lastCollectorMsg || ''}>
              <span>틱 수집기</span>
              <span className="muted">{settings?.autoCollector ? (nxtOn ? '평일 07:55~19:55' : '평일 08:45~15:35') : '꺼짐'}</span>
            </div>
            {sched?.lastCollectorMsg && <div className="jobs-auto-msg" title={sched.lastCollectorMsg}>{sched.lastCollectorMsg}</div>}
            <div
              className="jobs-auto-row"
              title={settings?.autoPostclose ? `거래일 ${postcloseAt(settings, nxtOn)} 이후 1회 (${nxtOn ? '프리/애프터 포함' : '정규장만'} 운용) (r003 종료 후, ①②③ 전부)${settings.postcloseEdgeAi ? ' + Edge AI' : ''}${settings.postcloseEmail ? ' + 선별 결과 메일 · 카카오톡' : ''}` : ''}
            >
              <span>장 마감 작업</span>
              <span className="muted">
                {settings?.autoPostclose ? `${postcloseAt(settings, nxtOn)}${settings.postcloseEdgeAi ? ' + AI' : ''}${settings.postcloseEmail ? ' + 메일' : ''}` : '꺼짐'}
              </span>
            </div>
            {sched?.lastPostcloseMsg && <div className="jobs-auto-msg" title={sched.lastPostcloseMsg}>{sched.lastPostcloseMsg}</div>}
            <div className="jobs-auto-row">
              <span>감시목록 복사</span>
              <span className="muted">{settings?.syncWatchlistToPeer ? '장 마감 후' : '꺼짐'}</span>
            </div>
            {sched?.lastSyncMsg && (
              <div className={`jobs-auto-msg${/fail|실패|않았/.test(sched.lastSyncMsg) ? ' err-text' : ''}`} title={sched.lastSyncMsg}>
                {sched.lastSyncMsg}
              </div>
            )}
            <button className="linklike small" onClick={() => setTab('settings')} title='설정/연결 탭의 "실행 위치 / 자동 실행"에서 바꿉니다'>
              자동 실행 설정
            </button>
          </div>
        )}
      </aside>

      <section className="jobs-main">
        <div className="jobs-main-head">
          <h3>{splitTitle(selRow?.title || sel)[0]}</h3>
          <span className="muted small" title={DESC[sel]}>
            {DESC_SHORT[sel] || DESC[sel]}
          </span>
        </div>
        <div className="job-form">
          {backfill ? (
            <>
              <DatePicker value={since} onChange={setBfSince} today={localYmd()} max={bfUntil} title="시작일 - 이 날짜부터 (기본: 가장 오래된 저장 날짜) · 굵은 날짜는 이미 수집된 날" marks={dateMarks} />
              <span className="muted">~</span>
              <DatePicker value={bfUntil} onChange={setBfUntil} today={localYmd()} max={yesterday} title="종료일 - 이 날짜까지 (기본: 어제 · 오늘은 장 마감 파이프라인이 수집)" marks={dateMarks} />
              <input
                type="number"
                min={1}
                max={400}
                style={{ width: 130 }}
                value={bfDays}
                onChange={(e) => setBfDays(e.target.value)}
                placeholder="일수 (비우면 전부)"
                title="이번에 수집할 날 수 - 미수집일 중 최근 날짜부터 이 날 수만큼 (비우면 기간 안의 미수집일 전부)"
              />
              <button
                type="button"
                className={`step-chip${bfEdge ? ' on' : ''}`}
                aria-pressed={bfEdge}
                title="Edge AI 재학습(g013)이 읽는 종목만 수집 - 그날과 다음 거래일의 학습 대상 종목 (하루 약 300종목, 전 종목 약 40분 -> 3~4분) · 일봉 이력(g025)은 하지 않음 · 그날은 전체 수집 기준으로는 미수집으로 남아 나중에 전체 수집을 하면 받은 종목은 건너뜀"
                onClick={() => setBfEdge(!bfEdge)}
              >
                Edge AI 종목만
              </button>
            </>
          ) : sel === 'unarchive' ? (
            <>
              <DatePicker value={uaFrom} onChange={setUaSince} today={localYmd()} max={uaTo} title="시작일 - 이 날짜부터 (기본: 가장 오래된 압축 날짜)" marks={dateMarks} />
              <span className="muted">~</span>
              <DatePicker value={uaTo} onChange={setUaUntil} today={localYmd()} max={localYmd()} title="종료일 - 이 날짜까지 (기본: 가장 최근 압축 날짜)" marks={dateMarks} />
            </>
          ) : sel === 'archive' ? (
            <span className="muted small" title={DESC.archive}>
              보존: 최근 {KEEP_DAYS} 데이터일{dataDays && dataDays.all.length > KEEP_DAYS ? ` (${md(dataDays.all[dataDays.all.length - KEEP_DAYS])} 부터)` : ''} · 그 이전은 압축
            </span>
          ) : sel === 'edge_ai' ? (
            <span className="muted small" title="Edge AI 재학습은 날짜를 받지 않습니다 - g013 은 데이터 폴더 중 아직 만들지 않은 날짜를 모두 만들고, g014 는 데이터셋 전체로 다음 시점 검증(실전 적용 판정)을 한 뒤 최근 60거래일로 배포 모델을 학습합니다">
              데이터셋: 아직 만들지 않은 날짜 전부 · 검증: 최근 120 데이터일 · 모델: 최근 60거래일
            </span>
          ) : (
            <DatePicker
              value={date}
              onChange={setDate}
              today={localYmd()}
              max={localYmd()}
              title="기준일 (누르면 달력, 기본은 오늘) - 굵은 날짜는 이미 데이터가 저장된 날"
              marks={pipeline ? dateMarks : undefined}
            />
          )}
          {(sel === 'postclose' || sel === 'edge_ai' || sel === 'collect' || backfill) && (
            <input
              type="number"
              min={1}
              max={32}
              style={{ width: 110 }}
              value={workers}
              onChange={(e) => setWorkers(e.target.value)}
              placeholder="작업자 수"
              title="g001 수집 스레드 / Edge AI 프로세스 수 (비우면 기본값)"
            />
          )}
          {busy && <i className="spinner" />}
          <span className="push-right" />
          <button disabled={busy || running !== sel} onClick={() => void stop()}>
            정지
          </button>
          <button className="primary" disabled={busy || !!running || !!problem} title={running ? '다른 작업이 실행 중입니다' : problem} onClick={() => void start()}>
            시작
          </button>
        </div>
        {pipeline && (
          <div className="step-chips">
            {stepChips.map((c, i) => (
              <span key={c.k} className="step-chip-wrap">
                {i > 0 && <span className="step-arrow">›</span>}
                <button type="button" className={`step-chip${step[c.k] ? ' on' : ''}`} aria-pressed={step[c.k]} title={c.title} onClick={() => choose(c.k, !step[c.k])}>
                  {c.num} {c.name}
                  <span className="code-tag step-code">({c.code})</span>
                </button>
              </span>
            ))}
            <span className="step-gap" />
            <button type="button" className={`step-chip${edgeAi ? ' on' : ''}`} aria-pressed={edgeAi} title="③ 감시목록 반영(r004) 뒤에 Edge AI 재학습(g013/g014/g024)을 이어서 실행" onClick={() => setEdgeAi(!edgeAi)}>
              + Edge AI
            </button>
            <button
              type="button"
              className={`step-chip${step.scan && email ? ' on' : ''}`}
              aria-pressed={step.scan && email}
              disabled={!step.scan}
              title={`② 종목 선별(g002)이 끝나면 선별 종목(본문)과 리포트 파일(첨부)을 이메일로 전송 (g002 --notify-email) · 카카오톡으로도 종목코드와 종목명을 전송 · ${local ? '이 PC' : '라즈베리파이'}의 ~/.mail/mail_config.json 설정 필요, 카카오톡은 같은 곳의 ~/.kakao 로그인 파일이 있을 때만 (없으면 메일만) · ②를 켜야 보냅니다 · 전송 결과는 아래 로그의 [EMAIL] / [KAKAO] 줄 (실패해도 작업은 계속)`}
              onClick={() => setEmail(!email)}
            >
              + 메일 · 카톡
            </button>
          </div>
        )}
        {pipeline && (
          <p className="small plan-line">
            {problem ? (
              <span className="warn-text">{problem}</span>
            ) : (
              <>
                <span className="muted">실행: </span>
                {planText}
                {step.collect && infoOk?.collected && <span className="muted"> · 이미 수집된 날짜입니다 - ①을 끄면 선별부터 합니다</span>}
                {step.apply && !isToday && <span className="warn-text"> · 과거 날짜({date}) 선별 기준으로 r004 감시목록이 바뀝니다</span>}
                {step.apply && !step.scan && infoOk?.picks && <span className="muted"> · {isoShow(infoOk.picks_mtime)}에 만든 선별 결과 {infoOk.picks.length}종목을 반영합니다</span>}
              </>
            )}
            {msg && <span className="muted"> · {msg}</span>}
          </p>
        )}
        {pipeline && <p className="small data-line">{dataLine()}</p>}
        {backfill && (
          <p className="small plan-line">
            {problem ? (
              <span className="warn-text">{problem}</span>
            ) : !missingOk ? (
              <span className="muted">미수집일 확인 중…</span>
            ) : (
              <>
                <span className="muted">실행: </span>
                {md(since)} ~ {md(missingOk.until || bfUntil)} 거래일 {missingOk.trading_days ?? 0}일 중 미수집 {missingOk.dates.length}일
                {bfCount && bfCount < missingOk.dates.length ? ` → 최근 ${bfDates.length}일` : ''} · 최근 날짜부터:{' '}
                <span className="mono" title={bfDates.join(' ')}>
                  {bfDates.slice(0, 15).map((d) => md(d) + (missingOk.incomplete?.[d] ? `(${missingOk.incomplete[d]}종목 실패)` : missingOk.edge_only?.includes(d) ? '(Edge AI만)' : missingOk.partial.includes(d) ? '*' : '')).join(', ')}
                  {bfDates.length > 15 ? ` 외 ${bfDates.length - 15}일` : ''}
                </span>
                {bfDates.some((d) => missingOk.partial.includes(d) && !missingOk.incomplete?.[d] && !missingOk.edge_only?.includes(d)) && <span className="muted"> · * 일부만 받은 날 (끝난 종목은 건너뛰고 이어받음)</span>}
                {bfDates.some((d) => missingOk.edge_only?.includes(d)) && <span className="muted"> · (Edge AI만) Edge AI 종목만 받은 날 (전체 수집은 받은 종목을 건너뜀)</span>}
                {bfEdge && <span className="muted"> · Edge AI 재학습 종목만 (하루 약 300종목, 일봉 이력 제외)</span>}
                {bfDates.some((d) => missingOk.incomplete?.[d]) && <span className="muted"> · (N종목 실패) 수집은 끝났지만 실패한 종목이 남은 날 (실패 종목만 다시 받음)</span>}
              </>
            )}
            {msg && <span className="muted"> · {msg}</span>}
          </p>
        )}
        {archiveJob && (
          <p className="small plan-line">
            {problem ? (
              <span className="warn-text">{problem}</span>
            ) : !dataDays ? (
              <span className="muted">데이터 날짜 확인 중…</span>
            ) : sel === 'archive' ? (
              <>
                <span className="muted">실행: </span>
                데이터일 {dataDays.all.length}일 중 압축됨 {dataDays.archived.length}일 · 이번에 압축 {toPack.length}일
                {toPack.length ? (
                  <span className="mono" title={toPack.join(' ')}>
                    {' '}({md(toPack[0])} ~ {md(toPack[toPack.length - 1])})
                  </span>
                ) : (
                  <span className="muted"> - 보존 기간 밖에 압축할 날이 없습니다 (시작해도 바뀌는 것 없음)</span>
                )}
              </>
            ) : (
              <>
                <span className="muted">실행: </span>
                {md(uaFrom)} ~ {md(uaTo)} 압축된 날짜 {uaDays.length}일을 원본으로 되돌림
                {uaDays.length ? <span className="muted"> · 하루 약 1~1.6GB 필요</span> : null}
              </>
            )}
            {msg && <span className="muted"> · {msg}</span>}
          </p>
        )}
        {!pipeline && !backfill && !archiveJob && msg && <p className="muted small">{msg}</p>}
        {running === sel && (
          <div className="job-progress">
            <div className="job-progress-line">
              <i className="job-dot run" />
              <b>{runStep ? STEP_LABEL[runStep.name] || runStep.name : '실행 중'}</b>
              {runStep?.date && <span className="muted mono">{md(runStep.date)}</span>}
              {prog && (
                <span className="muted">
                  {num(prog.i)} / {num(prog.n)} · {pct}%
                </span>
              )}
              <span className="push-right muted mono">{dur(runStep?.started_at || last?.started_at, null)}</span>
            </div>
            {prog && (
              <div className="job-bar">
                <i style={{ width: `${pct}%` }} />
              </div>
            )}
          </div>
        )}
        {pipeline && infoOk?.picks && (
          <div className="picks">
            <div className="picks-head">
              <b>선별 결과</b>
              <span className="muted small" title={infoOk.picks_file}>
                {date} · {infoOk.picks.length}종목{infoOk.picks_mtime ? ` · ${isoShow(infoOk.picks_mtime)}` : ''}
              </span>
              {infoOk.r004 && (
                <span className={`small ${infoOk.r004.applied ? 'ok-text' : 'muted'}`}>
                  {infoOk.r004.applied
                    ? 'r004 감시목록에 반영됨'
                    : `현재 r004: ${infoOk.r004.count}종목${infoOk.r004.scan_date ? ` (${infoOk.r004.scan_date} 선별)` : ''} - 아직 반영되지 않음`}
                </span>
              )}
            </div>
            <div className="pick-chips">
              {infoOk.picks.map((p) => (
                <button
                  type="button"
                  className="pick-chip"
                  key={p.code}
                  disabled={running === 'postclose'}
                  title={running === 'postclose' ? '파이프라인 실행 중 - 끝나면 차트로 볼 수 있습니다' : staysHere() ? `${p.name} - 누르면 다른 창(차트 · 현재가 등)에 표시` : `${p.name} 차트 보기`}
                  onClick={() => (staysHere() ? syncCode(p.code) : openChart(p.code))}
                >
                  {p.name} <span className="mono">{p.code}</span>
                </button>
              ))}
            </div>
          </div>
        )}
        {last && (
          <>
            <p className="muted small last-line">
              마지막 실행 {isoShow(last.started_at)}
              {last.args?.scheduled === true && <b title="스케줄러가 시작한 실행입니다 · 실행 단계는 설정/연결 탭의 자동 실행 설정을 따릅니다 (위 단계 선택과 무관)"> · 자동 실행 (스케줄러)</b>}
              {last.args?.scheduled === false && <b title="[시작] 버튼 또는 명령줄로 시작한 실행입니다"> · 수동 실행</b>}
              {last.name === 'backfill' ? (
                <>
                  {' '}· 기간 {last.args?.since ? md(last.args.since) : '?'} ~ {md(last.args?.date || '')}
                  {last.args?.edge_only ? ' · Edge AI 종목만' : ''}
                  {last.args?.dates ? ` · ${last.args.dates.length}일 중 ${last.steps.filter((s) => (s.name === 'collect' || s.name === 'collect_codes') && s.state === 'done').length}일 수집 완료 (최근부터)` : ''}
                </>
              ) : (
                last.name === 'edge_ai' ? null : <>{' '}· 기준일 {last.args?.date}</>
              )}
              {last.args?.email ? ' · 선별 결과 메일 · 카카오톡 전송' : ''}
              {pipeline && last.args?.scheduled === true && <span title="자동 실행의 단계(Edge AI·메일 포함 여부)는 설정/연결 탭의 자동 실행 설정을 따릅니다 - 위 단계 선택은 [시작]으로 직접 실행할 때만 적용됩니다."> · 단계는 자동 실행 설정을 따름</span>}
            </p>
            {last.error && <p className={last.state === 'failed' ? 'err-text small' : 'muted small'}>{last.error}</p>}
            {last.note && <p className="warn-text small">{last.note}</p>}
            {last.steps.length > 0 && (
              <table {...colTable(jobStepCols, 'grid job-steps')}>
                <ColGroup cols={jobStepCols} />
                <thead>
                  <ColTr cols={jobStepCols} head>
                    <th>단계<ColGrip cols={jobStepCols} i={0} /></th>
                    <th>상태<ColGrip cols={jobStepCols} i={1} /></th>
                    <th>rc<ColGrip cols={jobStepCols} i={2} /></th>
                    <th>소요<ColGrip cols={jobStepCols} i={3} /></th>
                    <th>명령<ColGrip cols={jobStepCols} i={4} /></th>
                  </ColTr>
                </thead>
                <tbody>
                  {(() => {
                    // sum row (user 2026-12-07): steps per state, non-zero rc, the steps' summed time and the run's wall time
                    const cnt: Record<string, number> = {};
                    for (const s of last.steps) cnt[s.state] = (cnt[s.state] || 0) + 1;
                    const rcBad = last.steps.filter((s) => s.rc !== null && s.rc !== undefined && s.rc !== 0).length;
                    const ms = (s: { started_at?: string | null; finished_at?: string | null }) => {
                      if (!s.started_at) return 0;
                      const t = (s.finished_at ? Date.parse(s.finished_at) : Date.now()) - Date.parse(s.started_at);
                      return Number.isFinite(t) && t > 0 ? t : 0;
                    };
                    const total = last.steps.reduce((a, s) => a + ms(s), 0);
                    const starts = last.steps.map((s) => s.started_at).filter((x): x is string => !!x).sort();
                    const ends = last.steps.map((s) => s.finished_at).filter((x): x is string => !!x).sort();
                    const t0 = new Date(0).toISOString();
                    return (
                      <ColTr cols={jobStepCols} className="row-total nohover">
                        <td>합계 {last.steps.length}단계</td>
                        <td>
                          {Object.entries(cnt).map(([st, k], i) => (
                            <span key={st}>
                              {i > 0 && ' · '}
                              <span className={stateClass(st)}>{stateText(st)}</span> {k}
                            </span>
                          ))}
                        </td>
                        <td className={`mono${rcBad ? ' err-text' : ''}`} title="rc 가 0 이 아닌 단계 수">{rcBad ? `오류 ${rcBad}` : ''}</td>
                        <td className="mono" title={starts.length ? `단계 소요 합 · 실행 구간 ${isoShow(starts[0])} ~ ${ends.length ? isoShow(ends[ends.length - 1]) : '실행 중'} (${dur(starts[0], ends.length && last.state !== 'running' ? ends[ends.length - 1] : null)})` : '단계 소요 합'}>
                          {total ? dur(t0, new Date(total).toISOString()) : ''}
                        </td>
                        <td className="muted small">{starts.length ? `실행 구간 ${dur(starts[0], ends.length && last.state !== 'running' ? ends[ends.length - 1] : null)}` : ''}</td>
                      </ColTr>
                    );
                  })()}
                  {last.steps.map((s, i) => (
                    <ColTr cols={jobStepCols} key={`${s.name}-${i}`} className="nohover">
                      <td>
                        {STEP_LABEL[s.name] || s.name}
                        {s.date && <span className="muted mono"> · {md(s.date)}</span>}
                      </td>
                      <td>
                        <span className={stateClass(s.state)}>{stateText(s.state)}</span>
                      </td>
                      <td className="mono">{s.rc ?? ''}</td>
                      <td className="mono" title={s.started_at ? `시작 ${isoShow(s.started_at)}` : ''}>
                        {dur(s.started_at, s.finished_at)}
                      </td>
                      <td className="mono wrap" title={s.argv.join(' ')}>
                        {s.argv.length ? shortCmd(s.argv) : <span className="muted">{s.note || ''}</span>}
                      </td>
                    </ColTr>
                  ))}
                </tbody>
              </table>
            )}
            {pipeline && last.state.startsWith('done') && lastApplied && last.steps.some((s) => s.name === 'apply' && s.state === 'done') && (
              <p className="small">
                새 감시목록은{' '}
                <button className="linklike" onClick={() => setTab('board')}>
                  종목 보드
                </button>
                의 감시목록 편집에서 확인·수정할 수 있습니다 (다음 r003 실행부터 적용).
                {r003Running && (
                  <>
                    {' '}
                    <span className="warn-text">r003이 실행 중입니다 - 새 감시목록은 재시작 후 반영됩니다</span> (
                    <button className="linklike" onClick={() => setTab('control')}>
                      제어
                    </button>
                    ).
                  </>
                )}
              </p>
            )}
          </>
        )}
        <div
          className="log-box mono"
          ref={logBox}
          title={log?.log || ''}
          onScroll={(e) => {
            const el = e.currentTarget;
            logStick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 24;
          }}
        >
          {log?.lines?.length ? log.lines.map((l, i) => <div key={i}>{l}</div>) : <span className="muted">로그 없음</span>}
        </div>
        {log?.log && <p className="muted small mono log-path">{log.log}</p>}
      </section>
    </div>
  );
}
