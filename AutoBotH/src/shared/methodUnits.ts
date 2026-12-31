/*
 * Update log
 * - [2026-12-24] type=feat - (agy P3) TargetsComposition vwap_tick_max / vwap_tick_over / vwap_tick_fill (r031 ranking VWAP tick cost
 *   filter); the ranking source 'vwap' reads "순위 추가 (VWAP 호가 상한 안)" (was "VWAP 선별", a split-only word)
 * - [2026-12-21] type=feat - (user: 타임라인 자동 = 4개 방식 대상, 방식 탭 = 그 방식 대상) MethodTargets.vrm (VRM_TARGET_CODES, the
 *   running bot's VRM list) in parseMethodTargets / parseDayTargets / methodMembership ('vrm'); targetUnion (자동)
 * - [2026-12-21] type=feat - TargetSrc 'reserve' (예비, 09:30 재평가), TargetsComposition.reserve, TargetsConfig.vrm_follow_vwap
 * - [2026-12-14] type=feat - (user 2026-12-14) liveNotes: r003's "신규 매수 재개" line ends a stop at once (was shown up to 11 min longer)
 * - [2026-12-14] type=feat - (user 2026-12-14) liveBlocks: why a real-order strategy is stopped now (the board's label)
 * - [2026-12-13] type=fix - (Codex 14th re-review) runStartMs: a status without its running field is a running bot's (not 0)
 * - [2026-12-13] type=fix - (Codex / Antigravity 8th re-review) a rule mode settled without the 조건값 (real buys on / dry-run) is
 *   methodRunning false too; the dry-run reason of a rule live unit whose 조건값 was not reported; the Edge AI-only switches by
 *   TRADING_STRATEGY_MODE alone; runningUnitsKo counts the rule trade running with its 조건값 not reported
 * - [2026-12-13] type=fix - (self-check 7) the Edge AI-only mode needs only TRADING_STRATEGY_MODE reported (its real orders / no
 *   paper whatever EDGE_ONLY_MODE says, as the summary); rule live units say a dry-run run (methodDryRun)
 * - [2026-12-13] type=fix - (Codex / Antigravity 7th re-review) rule units: methodRunning (the rule trade's mode in the running bot
 *   whichever 조건값 - RULE_TRADE_VARIANT alone not reported); the rule paper units are off when the real rule buys are (also in a
 *   dry-run); the VWAP fills-ledger warning does not claim paper buys the run did not report
 * - [2026-12-13] type=fix - (Codex 6th re-review) the run's own fills-ledger refusal is the VWAP live unit's block reason even when
 *   VWAP_LIVE_ORDERS was not reported; a paper unit whose method's real orders the run confirmed (live_orders) buys nothing new
 *   (false, not unknown); runNotes: the running r003's log lines only (method detail, timeline badges, the trades board)
 * - [2026-12-13] type=fix - (Codex / Antigravity review 4) the limits / VWAP exit values are part of the view (a 0 blocks the real
 *   orders: '실전 한도 (/ 청산값)이 0 이하'); edge_live gets the same liveBlocked / liveBlockedNext as vwap_live (AUTO_SELL_MODE,
 *   limits) and says a refusal by the run ('봇이 실전 주문을 켜지 않음'); a VWAP 'config' refusal no longer outlives settings the
 *   app can read (the next start follows them)
 * - [2026-12-13] type=fix - (Codex review 5) the run's live_orders.edge decides the Edge AI units as live_orders.vwap does the VWAP
 *   ones; a start line of the log ('on' / 'off') never overrides the run's own live_orders, and liveNotes takes the run's start
 *   (`since`) - a line of an earlier run of the day is not this run's
 * - [2026-12-13] type=fix - (Codex / Antigravity re-review) UnitInfo.switchRunning (the running bot's switches, for the card's
 *   current mode), liveBlockedNext (why the next start buys VWAP on paper), lastRunNote (bot stopped: the last run refused the
 *   real VWAP orders - status.last_run); dry-run live units say '주문 안 함 (dry-run)' (strategyModes blocks the orders); the
 *   VWAP block text says new buys = paper, real holdings = real exit orders
 * - [2026-12-12] type=change - (user "가상 or 실전 하나만") a paper unit's running state also needs its method's real-order switch
 *   reported (vwap_paper: vwapMode + vwapLive, rule paper: + ruleBuy) - the paper book buys only while the real orders are off
 * - [2026-11-30] type=feat - (user 2026-11-30) target composition mode 'split' (server r031 / g060): TargetsConfig mode /
 *   split_sizes, TargetsComposition mode / mode_fallback / tabs / vwap_extra / split_sizes, source 'vwap', targetSrcKo()
 * - [2026-12-24] type=feat - (user 2026-12-24) target composition mode 'unified' (server r031 compose_unified): the four methods
 *   watch the same symbols - the data job's selection (g002 picks) + the Edge AI model's selection (g060), unified_sizes, source
 *   'edgeai', TargetsComposition edge_ai / fill / unified_warn
 * - [2026-11-27] type=feat - 매매 방식 현황 dashboard (user 2026-11-27 mock-up + guide, Codex review): the five run units (규칙 /
 *   Edge AI 가상 · 실전 / VWAP 가상 · 실전) with what is STORED and what the RUNNING bot does kept apart, and the per-method
 *   target symbols (server RULE_ / EDGE_ / VWAP_TARGET_CODES). Everything here is read from the control state (r016) - no state
 *   is guessed: a bot that is not running or did not report gives 'botoff' / 'unknown', never "실행 중".
 *   Real and paper of one method are exclusive in the bot (real orders on -> its paper runner only closes).
 * - [2026-11-28] type=fix - user 2026-11-28: of a method's paper and real cards exactly one is ON (or none). The paper card's
 *   switch used to be "the method is in use" and stayed ON beside the real card - it read as both running. Now paper ON = the
 *   method on with real orders off, real ON = the method on with real orders on (what the bot does: one of the two).
 * - [2026-11-29] type=feat - six units (user 2026-11-28): the rule trade is two units, 규칙 Normal / 규칙 Extended (server
 *   RULE_TRADE_VARIANT - one of the two runs, like a method's paper / real pair). UnitKey 'rule' -> 'rule_normal' / 'rule_ext',
 *   UNIT_TAG (the small label beside the name), activeRuleUnit (the rule unit the day's rule records belong to).
 */

import type { ControlState } from './control';
import { ruleVariantOf, type PaperExitValue, type PaperModeState, type RuleVariant } from './paper';
import { strategyModes, type TradeStrategy } from './strategy';
import { kstDateTimeToEpoch } from './time';

export type UnitKey = 'rule_normal_paper' | 'rule_normal' | 'rule_ext_paper' | 'rule_ext' | 'edge_paper' | 'edge_live' | 'vwap_paper' | 'vwap_live';
export const UNIT_KEYS: UnitKey[] = ['rule_normal_paper', 'rule_normal', 'rule_ext_paper', 'rule_ext', 'edge_paper', 'edge_live', 'vwap_paper', 'vwap_live'];
export const UNIT_METHOD: Record<UnitKey, TradeStrategy> = { rule_normal_paper: 'rule', rule_normal: 'rule', rule_ext_paper: 'rule', rule_ext: 'rule', edge_paper: 'edge', edge_live: 'edge', vwap_paper: 'vwap', vwap_live: 'vwap' };
export const UNIT_MODE: Record<UnitKey, 'live' | 'paper'> = { rule_normal_paper: 'paper', rule_normal: 'live', rule_ext_paper: 'paper', rule_ext: 'live', edge_paper: 'paper', edge_live: 'live', vwap_paper: 'paper', vwap_live: 'live' };
export const UNIT_KO: Record<UnitKey, string> = { rule_normal_paper: '규칙 매매', rule_normal: '규칙 매매', rule_ext_paper: '규칙 매매', rule_ext: '규칙 매매', edge_paper: 'Edge AI 매매', edge_live: 'Edge AI 매매', vwap_paper: 'VWAP 매매', vwap_live: 'VWAP 매매' };
/** the small label beside the name: which of the method's units this is */
export const UNIT_TAG: Record<UnitKey, string> = { rule_normal_paper: 'Normal 가상', rule_normal: 'Normal', rule_ext_paper: 'Extended 가상', rule_ext: 'Extended', edge_paper: '가상', edge_live: '실전', vwap_paper: '가상', vwap_live: '실전' };
export const UNIT_SHORT: Record<UnitKey, string> = { rule_normal_paper: '규칙(Normal·가상)', rule_normal: '규칙(Normal)', rule_ext_paper: '규칙(Extended·가상)', rule_ext: '규칙(Extended)', edge_paper: 'AI(가상)', edge_live: 'AI(실전)', vwap_paper: 'VWAP(가상)', vwap_live: 'VWAP(실전)' };
/** [2026-12-25] (user dual-basis-swing-20261225 step 1) each method runs in ONE fixed mode: rules = real orders with the Extended
 *  values (Normal / paper gone), Edge AI = paper only (real orders off and not selectable), VWAP = real orders only (VRM too, its
 *  own card). The cards show only the on / off switch; r016 refuses the other modes and r001 TRADE_MODE_LOCK coerces them. */
export const METHOD_FIXED_MODE: Record<TradeStrategy, 'live' | 'paper'> = { rule: 'live', edge: 'paper', vwap: 'live' };
export const METHOD_FIXED_UNIT: Record<TradeStrategy, UnitKey> = { rule: 'rule_ext', edge: 'edge_paper', vwap: 'vwap_live' };
/** the rule unit of a variant / the variant of a rule unit (undefined: not a rule unit) */
export const RULE_UNIT: Record<RuleVariant, UnitKey> = { normal: 'rule_normal', extended: 'rule_ext' };
export const RULE_PAPER_UNIT: Record<RuleVariant, UnitKey> = { normal: 'rule_normal_paper', extended: 'rule_ext_paper' };
export const UNIT_VARIANT: Partial<Record<UnitKey, RuleVariant>> = { rule_normal_paper: 'normal', rule_normal: 'normal', rule_ext_paper: 'extended', rule_ext: 'extended' };

/** run: new entries by the running bot · pending: running and stored differ (applied by a restart) · closing: paper unit while
 *  the method places real orders (no new paper entries) · stop: off · botoff: the bot is not running · unknown: not reported */
export type UnitState = 'run' | 'pending' | 'closing' | 'stop' | 'botoff' | 'unknown';

export interface UnitInfo {
  key: UnitKey;
  method: TradeStrategy;
  mode: 'live' | 'paper';
  /** what the unit's switch shows (stored): rule = rule buys, paper = the method on with real orders off, live = the method on
   *  with real orders on - of a method's two cards at most one is on. null = the server does not know the key / not read yet */
  switchOn: boolean | null;
  /** the switch cannot be used here, and why ('' = usable) */
  locked: string;
  /** new entries of this unit under the STORED settings (after the next start) */
  entryStored: boolean | null;
  /** new entries of this unit in the RUNNING bot (null = not running / not reported) */
  entryRunning: boolean | null;
  state: UnitState;
  stateKo: string;
  /** [2026-12-13] vwap_live / edge_live: its switch is on but the method buys on paper, and why (AUTO_SELL_MODE / limits / refused) -
   *  the running bot's when it runs, else the next start's */
  liveBlocked?: string;
  /** [2026-12-13] what the switch is in the RUNNING bot (null = not running / not reported) - the card's current mode */
  switchRunning?: boolean | null;
  /** [2026-12-13] vwap_live / edge_live, bot running: why the NEXT start buys on paper though its switch is on (short reason) */
  liveBlockedNext?: string;
  /** [2026-12-13] vwap_live, bot stopped: the last run refused the real VWAP orders (fills ledger / settings) - may again */
  lastRunNote?: string;
  /** [2026-12-13, Codex 7th re-review] rule units: whether the running bot's rule trade enters in this mode at all, whichever
   *  조건값 (null = not known) - known while RULE_TRADE_VARIANT is not reported */
  methodRunning?: boolean | null;
  /** [2026-12-13] rule live units: the running bot's real rule buys are on but it runs as a dry-run (no order) */
  methodDryRun?: boolean;
}

type Modes = Pick<ControlState, 'strategy' | 'ruleBuy' | 'rulePaperMode' | 'ruleVariant' | 'paper' | 'paperLogOnly' | 'edgeLive' | 'vwapMode' | 'vwapLive' | 'autoSell'>
  & Partial<Pick<ControlState, 'edgeLiveLimits' | 'vwapLiveLimits' | 'vwapExit' | 'adaptiveExit' | 'strategySell'>> & { status?: ControlState['status'] };
/** [2026-12-13] the number records (limits / exit values) */
const NUM_KEYS = ['edgeLiveLimits', 'vwapLiveLimits', 'vwapExit'] as const;
type ModeKey = 'strategy' | 'ruleBuy' | 'rulePaperMode' | 'ruleVariant' | 'paper' | 'paperLogOnly' | 'edgeLive' | 'vwapMode' | 'vwapLive' | 'autoSell';
const KEYS: ModeKey[] = ['strategy', 'ruleBuy', 'rulePaperMode', 'ruleVariant', 'paper', 'paperLogOnly', 'edgeLive', 'vwapMode', 'vwapLive', 'autoSell'];
/** the same state with every running value dropped (what the next start would do) / required (what the running bot does) */
function view(c: Modes, which: 'stored' | 'running'): Modes {
  const mapMode = (m: PaperModeState | null | undefined): PaperModeState | null =>
    !m ? null : which === 'stored' ? { ...m, running: null } : { ...m, effective: m.running ?? '' };
  const mapNums = <T extends Record<string, PaperExitValue>>(rec: T | undefined): T | undefined => {
    if (!rec) return undefined;
    const o: Record<string, PaperExitValue> = {};
    for (const [kk, v] of Object.entries(rec)) o[kk] = which === 'stored' ? { ...v, running: null } : { ...v, effective: v.running ?? NaN };
    return o as T;
  };
  const out: Modes = {};
  for (const k of KEYS) {
    const m = c[k] as PaperModeState | undefined;
    if (m) (out as Record<string, unknown>)[k] = mapMode(m);
  }
  for (const k of NUM_KEYS) {
    const mapped = mapNums(c[k] as Record<string, PaperExitValue> | undefined);
    if (mapped) (out as Record<string, unknown>)[k] = mapped;
  }
  if (c.adaptiveExit) {
    out.adaptiveExit = {};
    for (const [s, rec] of Object.entries(c.adaptiveExit)) {
      if (rec) (out.adaptiveExit as Record<string, unknown>)[s] = mapNums(rec);
    }
  }
  if (c.strategySell) {
    out.strategySell = {};
    for (const [s, ss] of Object.entries(c.strategySell)) {
      if (ss) {
        (out.strategySell as Record<string, unknown>)[s] = {
          mode: mapMode(ss.mode),
          scope: mapMode(ss.scope),
          dayClose: mapMode(ss.dayClose),
        };
      }
    }
  }
  return out;
}
const runningKnown = (c: Modes, keys: readonly ModeKey[]): boolean => keys.every((k) => !c[k] || (c[k] as PaperModeState).running !== null);

const STATE_KO: Record<UnitState, string> = { run: '실행 중', pending: '적용 대기', closing: '신규 진입 중지', stop: '중지', botoff: '봇 꺼짐', unknown: '확인 불가' };

/** what the bot itself said beyond the settings [Codex review: a switch that is on is not always a method that buys] */
export interface UnitHints {
  /** r016 status.dry_run: the bot sends no order at all */
  dryRun?: boolean;
  /** the last start / block line of a real-order strategy in the day's log: 'off' = it said new buys are off (why), 'blocked' =
   *  stopped for now (a recent line) */
  liveNote?: Partial<Record<'edge' | 'vwap', 'on' | 'off' | 'blocked'>>;
}

/** [2026-12-13, Codex review 5] the running r003's start (its snapshot started_at, host time = KST) for liveNotes' `since`; 0 when
 *  the bot is not running / the start is not known */
export function runStartMs(st: ControlState['status'] | undefined): number {
  // (Codex 14th re-review) not "!st.running": a status without its running field is a running bot's (botRunningOf); its snapshot
  // start, when there is one, is this run's
  if (!st || st.running === false) return 0;
  const t = kstDateTimeToEpoch(st.snapshot?.started_at ?? '');
  return Number.isFinite(t) ? t : 0;
}

/** [2026-12-13, Codex 6th re-review] the lines of the running r003 only (`since` = runStartMs; 0 = all, e.g. a past day): what the
 *  board, the method detail and the timeline badges say about "now" must not come from an earlier run of the same day */
export function runNotes<T extends { lastTs: number }>(notes: readonly T[] | undefined, since: number): T[] {
  const all = notes ? [...notes] : [];
  return Number.isFinite(since) && since > 0 ? all.filter((n) => n.lastTs >= since) : all;
}

/** a block line older than this no longer says "stopped now" */
export const BLOCK_NOTE_FRESH_MS = 11 * 60 * 1000;

/** the newest start / block line of each real-order strategy (`ref`: the time of the last log line read) */
export function liveNotes(
  notes: { strategy: string; mode: string; kind: string; lastTs: number }[] | undefined,
  ref: number,
  /** [2026-12-13, Codex review 5] the running r003's start (epoch ms): lines before it belong to an earlier run (0 / NaN = all) */
  since = 0,
): NonNullable<UnitHints['liveNote']> {
  const out: NonNullable<UnitHints['liveNote']> = {};
  for (const n of notes || []) {
    if (n.mode !== 'live' || (n.strategy !== 'edge' && n.strategy !== 'vwap')) continue; // [2026-12-20] real-order strategies only (not vrm)
    if (Number.isFinite(since) && since > 0 && n.lastTs < since) continue;
    if (n.kind === 'on' || n.kind === 'off') out[n.strategy] = n.kind;
    else if (n.kind === 'blocked') out[n.strategy] = ref - n.lastTs <= BLOCK_NOTE_FRESH_MS ? 'blocked' : out[n.strategy] === 'blocked' ? 'on' : out[n.strategy];
    // [2026-12-14] r003 says when the stop is over: not "stopped" until the 11 minutes run out
    else if (n.kind === 'resumed' && out[n.strategy] === 'blocked') out[n.strategy] = 'on';
  }
  return out;
}

/** [2026-12-14] (user 2026-12-14) why each real-order strategy liveNotes calls 'blocked' is stopped: the text of its newest fresh
 *  block line, and the NXT after-session start of the run's last start line (blockShortKo) */
export function liveBlocks(
  notes: { strategy: string; mode: string; kind: string; lastTs: number; text?: string; after?: string }[] | undefined,
  ref: number,
  since = 0,
): Partial<Record<'edge' | 'vwap', { why: string; after?: string }>> {
  const state = liveNotes(notes, ref, since);
  const why: Partial<Record<'edge' | 'vwap', string>> = {};
  const after: Partial<Record<'edge' | 'vwap', string | undefined>> = {};
  for (const n of notes || []) {
    if (n.mode !== 'live' || (n.strategy !== 'edge' && n.strategy !== 'vwap')) continue;
    if (Number.isFinite(since) && since > 0 && n.lastTs < since) continue;
    if (n.kind === 'on' || n.kind === 'off') after[n.strategy] = n.kind === 'on' ? n.after : undefined;
    else if (n.kind === 'blocked' && ref - n.lastTs <= BLOCK_NOTE_FRESH_MS && n.text) why[n.strategy] = n.text;
  }
  const out: Partial<Record<'edge' | 'vwap', { why: string; after?: string }>> = {};
  for (const s of ['edge', 'vwap'] as const) {
    const w = why[s];
    if (state[s] === 'blocked' && w) out[s] = { why: w, ...(after[s] ? { after: after[s] } : {}) };
  }
  return out;
}

/** the switch (and why it is locked) of each unit from one set of values (`effective`): the stored ones, or the running ones */
function unitSwitches(c: Modes): Record<UnitKey, { switchOn: boolean | null; locked: string }> {
  const sm = c.strategy?.effective ?? null;
  const edgeOnly = sm === 'edge';
  const normal = sm === null || sm === 'normal';
  const variantStored: RuleVariant = ruleVariantOf(c.ruleVariant?.effective);
  const rulePaperStored = c.rulePaperMode ? c.rulePaperMode.effective === 'paper' : false;
  const methodOn: Record<TradeStrategy, boolean | null> = {
    rule: c.ruleBuy ? c.ruleBuy.effective === 'true' : c.strategy ? true : null,
    edge: c.paper ? c.paper.effective === 'paper' : null,
    vwap: c.vwapMode ? c.vwapMode.effective === 'paper' : null,
  };
  const out = {} as Record<UnitKey, { switchOn: boolean | null; locked: string }>;
  for (const key of UNIT_KEYS) {
    const method = UNIT_METHOD[key];
    const mode = UNIT_MODE[key];
    const variant = UNIT_VARIANT[key];
    let switchOn: boolean | null;
    let locked = '';
    if (variant) {
      if (mode === 'paper') {
        switchOn = !c.rulePaperMode ? null : rulePaperStored && variantStored === variant && methodOn.rule !== true;
        if (!c.rulePaperMode || (variant === 'extended' && !c.ruleVariant)) locked = '서버가 이 설정을 모릅니다';
        else if (!normal) locked = edgeOnly ? 'Edge AI 단독 모드' : '서버 매매 방식이 normal 이 아님';
      } else {
        switchOn = methodOn.rule === null ? null : methodOn.rule && variantStored === variant;
        if (!c.ruleBuy || (variant === 'extended' && !c.ruleVariant)) locked = '서버가 이 설정을 모릅니다';
        else if (!normal) locked = edgeOnly ? 'Edge AI 단독 모드' : '서버 매매 방식이 normal 이 아님';
      }
    } else {
      const live = method === 'edge' ? c.edgeLive : c.vwapLive;
      const liveOn = !!live && live.effective === 'true' && methodOn[method] === true;
      if (mode === 'paper') {
        switchOn = methodOn[method] === null ? null : methodOn[method] === true && !liveOn;
        if (switchOn === null) locked = '서버가 이 설정을 모릅니다';
        else if (method === 'edge' && !normal) locked = edgeOnly ? 'Edge AI 단독 모드 · 실전' : '서버 매매 방식이 normal 이 아님';
      } else {
        switchOn = live && methodOn[method] !== null ? liveOn : null;
        if (!live || methodOn[method] === null) locked = '서버가 이 설정을 모릅니다';
        // [Codex review] real orders beside the rule trade exist only in the normal mode (the server refuses them otherwise)
        else if (!normal) locked = method === 'edge' && edgeOnly ? '단독 모드 · 실전' : '서버 매매 방식이 normal 이 아님';
      }
      // TRADING_STRATEGY_MODE=edge: the Edge AI trade IS the real trade (no paper beside it) - the cards say so, locked
      if (method === 'edge' && edgeOnly) switchOn = mode === 'live';
    }
    out[key] = { switchOn, locked };
  }
  return out;
}

/** why the real VWAP orders did not / will not run, in words (r003 live_orders.vwap_refused) */
const refusedKo = (why: string): string =>
  why === 'dry_run' ? 'dry-run 실행' : why === 'fills_ledger' ? '체결 장부 없음 / 손상' : why === 'config' ? '자동 매도 방식 / 실전 한도 / 청산값 설정' : 'dry-run / 체결 장부';
/** [2026-12-13, Codex re-review] what the VWAP trade does with its live switch on but new buys on paper: new buys and the exits of
 *  real holdings told apart (r003 _edge_live_manage closes them with real orders - none at all in a dry-run) */
const blockedKo = (reason: string, dry: boolean, paperBuys: boolean | null = true, ledgerBad = false): string =>
  `${reason} · ${paperBuys === null ? '신규 가상 매수 여부 확인 안 됨' : paperBuys ? '신규 매수는 가상' : '신규 매수 없음 (후보 기록만)'}${dry ? ' (주문 없음)'
    // (Antigravity review 5) no / broken fills ledger: r003 cannot track (so not close) the VWAP real holdings - the user checks them
    : ledgerBad ? ' (체결 장부 이상 - 실전 보유분은 봇이 청산하지 못할 수 있음, 직접 확인)' : ' (실전 보유분은 실제 주문으로 청산)'}`;
/** [2026-12-13] the run refused real Edge AI orders its settings allowed (r003 _edge_live_setup: dry-run / fills ledger - it does not
 *  say which) */
const EDGE_REFUSED_KO = '봇이 실전 주문을 켜지 않음 (dry-run / 체결 장부 / 설정)';

/** `botRunning`: botRunningOf (shared/strategy) - r016 status.running, a status without it beside reported running values = true (null =
 *  no status yet / unreachable / not known) */
export function unitInfos(c: Modes, botRunning: boolean | null, hints: UnitHints = {}): UnitInfo[] {
  // [2026-12-13] status: the running r003's own word on its real VWAP orders (snapshot.live_orders) - the running view.
  // (Codex / Antigravity re-review) the stored view takes it only for a refusal by the run itself (its settings allowed the real
  // orders: dry-run / fills ledger) that a restart keeps (not a dry-run the next start drops) - a stopped-by-settings run
  // (VWAP live off, AUTO_SELL_MODE) leaves the stored view to the stored settings, so the restart badge stays
  const st = c.status;
  const running = strategyModes({ ...view(c, 'running'), status: st });
  const lo = botRunning === true ? st?.snapshot?.live_orders : undefined;
  // (re-review) the run refused real VWAP orders its settings allowed - or said so itself (dry-run / fills ledger: settings-free)
  const vwapRefused = botRunning === true && running.vwap.live === false
    && (strategyModes(view(c, 'running')).vwap.live === true || (lo?.vwap === false && (lo.vwap_refused === 'dry_run' || lo.vwap_refused === 'fills_ledger')));
  // (re-review) why the run refused them: r003 live_orders.vwap_refused (an older r003: a dry-run run = dry_run)
  const refusedWhy = !vwapRefused ? '' : lo?.vwap_refused || (st?.dry_run === true ? 'dry_run' : '');
  // a dry-run refusal: the next start's own dry_run decides (r003.env, status.desired - both directions); fills ledger / settings
  // limits: a restart refuses them again
  // (review 4) a 'config' refusal (AUTO_SELL_MODE / limits / exit values): the app reads those settings itself - the next start
  // follows them, the old refusal does not stay
  const vwapCfgKnown = !!(c.strategySell?.vwap?.mode ?? c.autoSell) && !!c.vwapLiveLimits && (!!c.adaptiveExit?.vwap || !!c.vwapExit);
  const refusalStays = vwapRefused && refusedWhy !== 'dry_run' && !(refusedWhy === 'config' && vwapCfgKnown);
  // (review 4) the run refused real Edge AI orders its own settings allowed (not a dry-run: that one says itself)
  const edgeRefused = botRunning === true && lo?.edge === false && (c.strategy?.running ?? null) !== 'edge'
    && st?.dry_run !== true && !hints.dryRun && strategyModes(view(c, 'running')).edge.live === true;
  const stored = strategyModes({ ...view(c, 'stored'), ...(st ? { status: { ...st, running: false } } : {}) }, { vwapOff: refusalStays });
  // dry-run now (running: the run's own, else the next start's)
  const dryNow = botRunning === true ? st?.dry_run === true || !!hints.dryRun : st?.desired?.dry_run === true;
  const dryNext = st?.desired?.dry_run === true;
  const edgeOnlyRunning = (c.strategy?.running ?? null) === 'edge';
  // [2026-11-29] the rule trade's two units: the stored / running RULE_TRADE_VARIANT picks one (a server without the key: normal)
  const variantStored: RuleVariant = ruleVariantOf(c.ruleVariant?.effective);
  const variantRunning: RuleVariant = ruleVariantOf(c.ruleVariant ? c.ruleVariant.running : 'normal');
  // (Antigravity review 5) Edge AI real orders need AUTO_SELL_MODE too (r003 _edge_live_config_ok)
  const methodKeys: Record<TradeStrategy, ModeKey[]> = { rule: ['strategy', 'ruleBuy', 'ruleVariant'], edge: ['strategy', 'paper', 'edgeLive', 'paperLogOnly', 'autoSell'], vwap: ['strategy', 'vwapMode', 'vwapLive', 'autoSell'] };
  // [2026-12-13, Codex review] the real-order switch a paper unit waits on: not reported (key missing) = unknown, not "run"
  const liveKey: Partial<Record<TradeStrategy, ModeKey>> = { rule: 'ruleBuy', vwap: 'vwapLive' };
  const sw = unitSwitches(c);
  // [2026-12-13, Codex re-review] the running bot's switches (its snapshot known and every key of the unit reported)
  const swRun = botRunning === true && st?.applied_state_known !== false ? unitSwitches(view(c, 'running')) : null;
  const switchKeys: Record<TradeStrategy, ModeKey[]> = { rule: ['strategy', 'ruleBuy', 'ruleVariant'], edge: ['strategy', 'paper', 'edgeLive'], vwap: ['strategy', 'vwapMode', 'vwapLive'] };
  return UNIT_KEYS.map((key) => {
    const method = UNIT_METHOD[key];
    const mode = UNIT_MODE[key];
    const s = stored[method];
    const r = running[method];
    const variant = UNIT_VARIANT[key];
    let entryStored = mode === 'live' ? s.live : s.paper;
    if (variant && entryStored !== null) entryStored = entryStored && variantStored === variant;
    // [2026-12-12] a paper unit runs only while its method's real orders are off: their switch must be reported too
    // [2026-12-13, Codex re-review] the run said whether its real VWAP orders are on (live_orders.vwap): the live unit needs no
    // reported key, the paper unit only the VWAP trade mode
    const loVwap = method === 'vwap' && typeof lo?.vwap === 'boolean';
    // (Codex review 5) the same for the Edge AI units (live_orders.edge; not the Edge AI-only mode, where it is the main trade)
    const loEdge = method === 'edge' && typeof lo?.edge === 'boolean' && !edgeOnlyRunning;
    // (self-check 7) the Edge AI-only mode: the main trade's real orders whatever EDGE_ONLY_MODE says, no paper (r003
    // _make_edge_only_runner / strategyModes edgeOnly) - only TRADING_STRATEGY_MODE needs to be reported
    const keys: readonly ModeKey[] = method === 'edge' && edgeOnlyRunning ? ['strategy'] : loVwap ? (mode === 'live' ? [] : ['vwapMode'])
      : loEdge ? (mode === 'live' ? [] : ['strategy', 'paper', 'paperLogOnly'])
      : variant && mode === 'paper' ? ['strategy', 'rulePaperMode', 'ruleVariant', 'ruleBuy'] : methodKeys[method];
    const lk = mode === 'paper' && !loVwap && !loEdge ? liveKey[method] : undefined;
    const known = botRunning === true && runningKnown(c, keys) && (!lk || !!c[lk]);
    let entryRunning = known ? (mode === 'live' ? r.live : r.paper) : null;
    // (Codex 6th re-review) the run said its real orders of the method are on (live_orders): its paper book buys nothing new
    // (one of the two) - known without the paper keys. (Antigravity 7th re-review) the rule trade too: its real buys on (also in a
    // dry-run, r033 make_runner live_on = the setting) settle the paper side (strategyModes: paper false)
    if (mode === 'paper' && entryRunning === null && botRunning === true && (loEdge || loVwap || method === 'rule')
      && r.paper === false && (r.live === true || !!r.dryRun)) entryRunning = false;
    // (Codex 7th re-review) a rule unit whose 조건값 alone was not reported: the method's own answer for this mode
    let methodRunning: boolean | null | undefined;
    if (variant) {
      const mKeys = keys.filter((k) => k !== 'ruleVariant');
      methodRunning = botRunning === true && runningKnown(c, mKeys) && (!lk || !!c[lk]) ? (mode === 'live' ? r.live : r.paper) : null;
      if (entryRunning === null && methodRunning === false) entryRunning = false;     // neither 조건값 enters
      // (Codex / Antigravity 8th re-review) the mode settled without the 조건값 (the real rule buys on: no paper buy, also in a
      // dry-run) is the method's answer too
      if (methodRunning === null && entryRunning === false) methodRunning = false;
    }
    if (variant && entryRunning !== null) entryRunning = entryRunning && variantRunning === variant;
    // Edge AI real orders beside the rule trade need the Edge AI trade itself on in the running bot (r003 _edge_live_config_ok)
    // (review 5) not when the run itself said its real Edge AI orders are on (live_orders.edge)
    if (key === 'edge_live' && entryRunning && !edgeOnlyRunning && !loEdge && c.paper && c.paper.running !== 'paper') entryRunning = false;
    const { switchOn, locked } = sw[key];
    // (Antigravity 8th re-review) the Edge AI-only mode: its switches follow TRADING_STRATEGY_MODE alone (unitSwitches edgeOnly)
    const swKeys: readonly ModeKey[] = variant && mode === 'paper' ? ['strategy', 'rulePaperMode', 'ruleVariant', 'ruleBuy']
      : method === 'edge' && edgeOnlyRunning ? ['strategy'] : switchKeys[method];
    const switchRunning = swRun && runningKnown(c, swKeys) && swKeys.some((k) => !!c[k]) ? swRun[key].switchOn : null;
    let state: UnitState;
    if (botRunning === null) state = 'unknown';
    else if (!botRunning) state = entryStored ? 'botoff' : 'stop';
    else if (entryRunning === null) state = 'unknown';
    else if (entryRunning) state = entryStored === false ? 'pending' : 'run';
    else if (entryStored) state = 'pending';
    else if (mode === 'paper' && r.live) state = 'closing';
    else state = 'stop';
    let stateKo = STATE_KO[state];
    if (state === 'pending') stateKo = entryRunning ? '실행 중 · 재시작 후 꺼짐' : '적용 대기 · 재시작 후 켜짐';
    if (state === 'pending' && key === 'edge_paper' && !entryRunning && c.paper?.running === 'paper' && c.paperLogOnly?.running === 'true')
      stateKo = '후보 기록만 · 재시작 후 가상 매수';
    if (state === 'closing') stateKo = '신규 진입 중지 · 실전 우선';
    if (state === 'botoff') stateKo = '봇 꺼짐 · 설정 ON';
    if (state === 'unknown' && methodRunning === true) stateKo = '실행 중 · 조건값 확인 안 됨';
    // [Codex review] Edge AI paper on with "candidates only" (EDGE_ONLY_LOG_ONLY): the card is on but it buys nothing on paper
    if (key === 'edge_paper' && switchOn && !entryStored && c.paperLogOnly?.effective === 'true' && (state === 'stop' || state === 'botoff'))
      stateKo = botRunning ? '후보 기록만 (가상 매수 안 함)' : '봇 꺼짐 · 후보 기록만';
    // [2026-12-13, Codex re-review] dry-run (strategyModes: no real order in any method): the live unit says so
    // (the VWAP live unit says it in liveBlocked)
    if (mode === 'live' && method !== 'vwap') {
      // (Antigravity 8th re-review) the rule live unit whose 조건값 alone was not reported: the dry-run of its method (methodRunning
      // false only by the dry-run here - r.dryRun = the real rule buys on)
      const runDry = botRunning === true && !!r.dryRun && (switchRunning === true || (!!variant && switchRunning === null && methodRunning === false));
      const nextDry = !!s.dryRun && switchOn === true;
      if (state === 'stop' && (runDry || nextDry)) stateKo = runDry ? '주문 안 함 (dry-run)' : '주문 안 함 (다음 시작 dry-run)';
      else if (state === 'pending' && !entryRunning && runDry) stateKo = '주문 안 함 (dry-run) · 재시작 후 실제 주문';
    }
    if (state === 'pending' && mode === 'live' && entryRunning && s.dryRun && method !== 'vwap') stateKo = '실행 중 · 재시작 후 주문 안 함 (dry-run)';
    if (key === 'edge_live' && edgeRefused && switchRunning === true) stateKo = state === 'pending' ? `${EDGE_REFUSED_KO} · 재시작 후 다시 시도` : EDGE_REFUSED_KO;
    // (Codex review 5) a start line ('on' / 'off') says what a run started with - the run's own live_orders say it for this run
    const noteOf = (): 'on' | 'off' | 'blocked' | undefined => {
      const n = method === 'rule' ? undefined : hints.liveNote?.[method];
      return n !== 'blocked' && method !== 'rule' && typeof lo?.[method] === 'boolean' ? undefined : n;
    };
    if (state === 'run' && mode === 'live') {
      const note = noteOf();
      if (hints.dryRun) {
        state = 'stop';
        stateKo = '주문 안 함 (dry-run)';
        entryRunning = false;
      } else if (note === 'off') {
        state = 'stop';
        stateKo = '신규 매수 꺼짐 (봇 기록)';
        entryRunning = false;
      } else if (note === 'blocked') {
        state = 'closing';
        stateKo = '신규 매수 중단 (봇 기록)';
        entryRunning = false;
      } else if (method !== 'rule' && typeof lo?.[method] !== 'boolean') stateKo = '실행 중 (설정 기준)';   // not the bot's own word
    }
    // still running until the restart, but the bot said it stopped buying [Codex review]
    if (state === 'pending' && mode === 'live' && entryRunning) {
      const note = noteOf();
      if (hints.dryRun) stateKo = '주문 안 함 (dry-run) · 재시작 후 꺼짐';
      else if (note === 'off') stateKo = '신규 매수 꺼짐 (봇 기록) · 재시작 후 꺼짐';
      else if (note === 'blocked') stateKo = '신규 매수 중단 (봇 기록) · 재시작 후 꺼짐';
      if (hints.dryRun || note === 'off' || note === 'blocked') entryRunning = false;
    }
    // [2026-12-13, Codex re-review] the VWAP real-order switch is on but the VWAP trade buys on paper: say why on the live unit -
    // the running bot's reason while it runs (its own switch), the next start's otherwise; liveBlockedNext = the next start's
    // reason while the bot runs (the card's restart note)
    let liveBlocked: string | undefined;
    let liveBlockedNext: string | undefined;
    let lastRunNote: string | undefined;
    // (review 4) the same for the Edge AI live unit: AUTO_SELL_MODE / limits (r003 _edge_live_config_ok)
    const side = key === 'vwap_live' ? 'vwap' : key === 'edge_live' ? 'edge' : null;
    const hasVwapAdaptive = !!c.adaptiveExit?.vwap;
    const sellMode = side === 'edge' ? (c.strategySell?.edge?.mode ?? c.autoSell) : side === 'vwap' ? (c.strategySell?.vwap?.mode ?? c.autoSell) : c.autoSell;
    const limitsBad = (which: 'stored' | 'running'): boolean => {
      const recs = side === 'edge' ? [c.edgeLiveLimits] : side === 'vwap' ? (hasVwapAdaptive ? [c.vwapLiveLimits] : [c.vwapLiveLimits, c.vwapExit]) : [];
      return recs.some((rec) => !!rec && Object.values(rec as Record<string, PaperExitValue>).some((v) => {
        const n = which === 'stored' ? v.effective : v.running;
        return n !== null && Number.isFinite(n) && n <= 0;
      }));
    };
    const limitsKo = side === 'vwap' && !hasVwapAdaptive ? '실전 한도 / 청산값이 0 이하' : '실전 한도가 0 이하';
    // the Edge AI paper book buys while the real orders are blocked by the settings - not with 후보 기록만 (EDGE_ONLY_LOG_ONLY)
    const paperBuys = (which: 'stored' | 'running'): boolean =>
      side !== 'edge' || (which === 'stored' ? c.paperLogOnly?.effective : c.paperLogOnly?.running) !== 'true';
    const nextReason = (): string => {
      if (!side || !switchOn || entryStored !== false || (side === 'vwap' && !stored.vwap.paper)) return '';
      if (sellMode && sellMode.effective !== 'all') return '자동 매도 방식이 all 이 아님';
      if (limitsBad('stored')) return limitsKo;
      if (side === 'edge') return '';   // dry-run / a refusal: the unit's state says it (the paper book buys nothing then)
      if (dryNext) return '다음 시작이 dry-run';
      if (refusalStays) return `봇이 실전 주문을 켜지 않음 (${refusedKo(refusedWhy)})`;
      return '';
    };
    if (side) {
      if (botRunning === true) {
        // (re-review) the running bot: its own values - real orders going out are never shown as paper (a stored change waits
        // for the restart: 'pending'); an unreported AUTO_SELL_MODE says nothing (absent key = an older server without the gate)
        const asRun = sellMode ? sellMode.running : 'all';
        // (Antigravity re-review) only while the running bot really trades the method: not one that is off
        const methodRun = side === 'vwap' ? c.vwapMode?.running === 'paper' : c.paper?.running === 'paper' && !edgeOnlyRunning;
        // (Codex 6th re-review) the run's own fills-ledger refusal first, whether or not its live switch key was reported: the
        // ledger warning is not replaced by the plain exit line
        const ledgerNow = side === 'vwap' && vwapRefused && refusedWhy === 'fills_ledger';
        if (entryRunning === true || (switchRunning !== true && !ledgerNow)) liveBlocked = undefined;
        // (Codex 7th re-review) the paper side not reported (VWAP_TRADE_MODE): not "신규 매수는 가상"
        else if (ledgerNow) liveBlocked = blockedKo(`봇이 실전 주문을 켜지 않음 (${refusedKo(refusedWhy)})`, dryNow, runningKnown(c, ['vwapMode']) ? true : null, true);
        else if (methodRun && asRun !== null && asRun !== 'all')
          liveBlocked = blockedKo('자동 매도 방식이 all 이 아님 (실행 중)', dryNow, paperBuys('running'));
        else if (methodRun && limitsBad('running')) liveBlocked = blockedKo(`${limitsKo} (실행 중)`, dryNow, paperBuys('running'));
        else if (side === 'vwap' && vwapRefused)
          liveBlocked = blockedKo(`봇이 실전 주문을 켜지 않음 (${refusedKo(refusedWhy)})`, refusedWhy === 'dry_run' || dryNow, true, refusedWhy === 'fills_ledger');
        liveBlockedNext = nextReason() || undefined;
      } else if (switchOn) {
        const why = nextReason();
        if (why) liveBlocked = blockedKo(why, dryNext, paperBuys('stored'), refusalStays && refusedWhy === 'fills_ledger' && why.startsWith('봇이'));
        // (Codex re-review) the bot is stopped: the last run refused them though its settings allowed them (fills ledger /
        // settings) - nothing proves the next start does better, so the card says it (status.last_run). (review 4) a settings
        // refusal only while the app cannot read those settings itself
        const last = botRunning === false && side === 'vwap' ? st?.last_run?.live_orders : undefined;
        if (!why && entryStored === true && last?.vwap === false && (last.vwap_refused === 'fills_ledger' || (last.vwap_refused === 'config' && !vwapCfgKnown)))
          lastRunNote = `지난 실행에서 실전 주문이 켜지지 않음 (${refusedKo(last.vwap_refused)}) - 다음 시작도 같을 수 있음`;
      }
      if (liveBlocked && state === 'stop') stateKo = liveBlocked;
    }
    return {
      key, method, mode, switchOn, locked, entryStored, entryRunning, state, stateKo, switchRunning,
      ...(liveBlocked ? { liveBlocked } : {}), ...(liveBlockedNext ? { liveBlockedNext } : {}), ...(lastRunNote ? { lastRunNote } : {}),
      ...(variant ? { methodRunning } : {}), ...(variant && mode === 'live' && methodRunning === false && r.dryRun ? { methodDryRun: true } : {}),
    };
  });
}

/** [2026-11-29] the rule unit the day's rule records belong to: the running bot's variant, else the stored one (the log does not
 *  say which variant wrote a line - one variant runs at a time) */
export function activeRuleUnit(c: Pick<ControlState, 'ruleVariant'>, botRunning: boolean | null): UnitKey {
  const v = c.ruleVariant;
  return RULE_UNIT[ruleVariantOf(botRunning && v && v.running !== null ? v.running : v?.effective)];
}

/** [2026-12-31] (user "각 매매 방식별로 보이도록") the tile a method opens with - every tile can be picked, running or not: the picked one,
 *  the running one (live day), the path with records on that day, the one switched on, else the path the method is fixed to */
export function viewUnitOf(
  m: TradeStrategy,
  units: UnitInfo[],
  o: { picked: UnitKey | null; liveNow: boolean; ruleUnit: UnitKey; records: { live: number; paper: number } },
): UnitKey {
  if (o.picked && UNIT_METHOD[o.picked] === m) return o.picked;
  const mine = units.filter((u) => u.method === m);
  const run = mine.find((u) => u.entryRunning === true)?.key;
  if (o.liveNow && run) return run;
  if (m === 'rule') return o.ruleUnit;            // the log keeps the rule records under the variant in use
  if (o.records.live > 0) return m === 'edge' ? 'edge_live' : 'vwap_live';
  if (o.records.paper > 0) return m === 'edge' ? 'edge_paper' : 'vwap_paper';
  return run ?? mine.find((u) => u.switchOn === true)?.key ?? METHOD_FIXED_UNIT[m];
}

/** units whose new entries the running bot confirmed */
export const runningUnits = (units: UnitInfo[]): number => units.filter((u) => u.entryRunning === true).length;
/** [2026-12-13, Codex re-review] "n / total", or '확인 불가' when no unit's state is known (the running bot's snapshot is not there
 *  yet - 0 would read as "nothing runs") */
/** (Codex 8th re-review) the rule trade running with its 조건값 not reported: one of its units enters, which one is not known */
export const runningUnitsKo = (units: UnitInfo[]): string => {
  if (units.length && units.every((u) => u.state === 'unknown' && u.methodRunning !== true)) return '확인 불가';
  const vu = units.some((u) => u.entryRunning === null && u.methodRunning === true);
  return vu ? `${runningUnits(units) + 1} / ${units.length} (조건값 확인 안 됨)` : `${runningUnits(units)} / ${units.length}`;
};

// ---- per-method target symbols ------------------------------------------------------------------------------------------------
export const METHOD_TARGET_KEYS: Record<TradeStrategy, string> = { rule: 'RULE_TARGET_CODES', edge: 'EDGE_TARGET_CODES', vwap: 'VWAP_TARGET_CODES' };
export const METHOD_TARGET_MAX = 300;

export interface MethodTargetState {
  /** stored list (the next start); empty = the method's whole scope */
  effective: string[];
  /** the running bot's list; null = not running / a bot from before the lists */
  running: string[] | null;
  pending: boolean;
}
/** [2026-12-21] vrm: the VRM target list (r001 VRM_TARGET_CODES; empty = VRM buys nothing, Codex High 12-21) - not a TradeStrategy */
export type TargetMethod = TradeStrategy | 'vrm';
export const VRM_TARGET_KEY = 'VRM_TARGET_CODES';
export type MethodTargets = Partial<Record<TargetMethod, MethodTargetState>>;
const TARGET_KEYS: Record<TargetMethod, string> = { ...METHOD_TARGET_KEYS, vrm: VRM_TARGET_KEY };

const codes = (v: unknown): string[] | null => (Array.isArray(v) && v.every((x) => typeof x === 'string') ? (v as string[]).slice().sort() : null);

/** `get RULE_TARGET_CODES EDGE_TARGET_CODES VWAP_TARGET_CODES` data -> state (a method the server does not know is left out) */
export function parseMethodTargets(data: unknown): MethodTargets {
  const vals = (data as { values?: Record<string, Record<string, unknown>> } | null)?.values;
  const out: MethodTargets = {};
  for (const m of Object.keys(TARGET_KEYS) as TargetMethod[]) {
    const v = vals?.[TARGET_KEYS[m]];
    const eff = codes(v?.effective);
    if (!v || !eff) continue;
    const run = v.running === null || v.running === undefined ? null : codes(v.running);
    out[m] = { effective: eff, running: run, pending: !!v.pending || (run !== null && run.join(',') !== eff.join(',')) };
  }
  return out;
}

/** the list the board marks rows with: the running bot's when it is known, else the stored one. `from` says which */
export function targetsInUse(t: MethodTargetState | undefined, botRunning: boolean | null = false): { list: string[]; from: 'running' | 'stored' | 'none' | 'unknown' } {
  if (!t) return { list: [], from: 'none' };
  if (t.running !== null) return { list: t.running, from: 'running' };
  // [Codex review] the bot runs but did not report its list: the stored list may not be what it uses - nothing is marked
  if (botRunning !== false) return { list: [], from: 'unknown' };
  return { list: t.effective, from: 'stored' };
}

/** [2026-12-28] every code on a method's target list (union, sorted): what the symbol lists offer before the day's log names a symbol */
export function targetCodesOf(targets: MethodTargets | undefined, botRunning: boolean | null): string[] {
  const out = new Set<string>();
  for (const m of Object.keys(TARGET_KEYS) as TargetMethod[]) for (const c of targetsInUse(targets?.[m], botRunning).list) out.add(c);
  return [...out].sort();
}

/** what to store for a picked set: all watched symbols picked (or none) = no list. Codes outside `watched` that are kept stay. */
export function targetListToStore(picked: Iterable<string>, watched: string[]): string[] {
  const set = new Set(picked);
  const all = watched.length > 0 && watched.every((c) => set.has(c));
  if (!set.size || (all && [...set].every((c) => watched.includes(c)))) return [];
  return [...set].filter((c) => /^[0-9A-Z]{6}$/.test(c)).sort();
}

/** [2026-11-30] is `code` a target of each method? A method without a list (empty = its whole scope), one the server does not know
 *  and one whose running list is unknown count every symbol */
export function methodMembership(targets: MethodTargets | undefined, botRunning: boolean | null): (m: TargetMethod, code: string | null | undefined) => boolean {
  const sets = {} as Record<TargetMethod, Set<string> | null>;
  for (const m of Object.keys(TARGET_KEYS) as TargetMethod[]) {
    const t = targetsInUse(targets?.[m], botRunning);
    // [2026-12-21] (Codex High) a known empty VRM list = VRM buys nothing (bot r001 METHOD_TARGET_EMPTY_IS_NONE) - not every symbol
    sets[m] = t.from === 'running' || t.from === 'stored' ? (t.list.length ? new Set(t.list) : m === 'vrm' ? new Set() : null) : null;
  }
  return (m, code) => !!code && (sets[m] === null || sets[m]!.has(code));
}

/** [2026-12-05] r016 `targets history --date D` data (the lists the bot traded with on D, from the change history) -> state, as a
 *  running list so methodMembership uses it whether a bot runs now or not. A method the answer lacks is left out (= every symbol) */
export function parseDayTargets(data: unknown): MethodTargets {
  const vals = (data as { values?: Record<string, { codes?: unknown }> } | null)?.values;
  const out: MethodTargets = {};
  for (const m of Object.keys(TARGET_KEYS) as TargetMethod[]) {
    const c = codes(vals?.[TARGET_KEYS[m]]?.codes);
    if (c) out[m] = { effective: c, running: c, pending: false };
  }
  return out;
}

export const targetsKo = (list: string[]): string => (list.length ? `${list.length}종목 지정` : '전체 (지정 없음)');

// ---- automatic composition of the target lists (server r031 / r016 `targets`) -------------------------------------------------
/** [2026-11-27] user 2026-11-27: A = the scanner's picks; rule = A + the scan ranking up to sizes.rule (30); Edge AI = A + the
 *  ranking after that up to sizes.edge (50); VWAP = the union. include / exclude: kept from day to day. auto: the post-close job
 *  composes (false: it copies the picks as before; the composition can still be applied by hand). */
export interface TargetsConfig {
  auto: boolean;
  /** [2026-11-30] 'split' (user 2026-11-30, the server default): each method its own symbols - Select (g002 picks) / VWAP / Edge AI
   *  from the scan job's selection (g060), none in two lists; 'ranking': A + the scan ranking (above) */
  mode?: 'split' | 'ranking' | 'unified';
  /** [2026-12-24] unified: data job picks (rule) + Edge AI selection (edge) - 20 + 20 = the common 40 */
  unified_sizes?: { rule: number; edge: number };
  /** [2026-11-30] split: how many of each selection list become the method's targets (rule 25 / VWAP 15 / Edge AI 50) */
  split_sizes?: Record<TradeStrategy, number>;
  sizes: { rule: number; edge: number };
  exclude_funds: boolean;
  include: Record<TradeStrategy, string[]>;
  exclude: Record<TradeStrategy, string[]>;
  /** [2026-12-21] (user) the VRM list follows the VWAP list (server r031, default on); missing on an older server */
  vrm_follow_vwap?: boolean;
  updated_at?: string;
  updated_by?: string;
}
/** where a watched symbol of the composition comes from */
/** [2026-12-21] 'reserve': a method's reserve symbol (watched, not a target - the 09:30 re-evaluation may swap it in) */
/** [2026-12-24] 'edgeai': a pick of the Edge AI model's selection (unified) */
export type TargetSrc = 'A' | 'rule' | 'edge' | 'vwap' | 'manual' | 'reserve' | 'edgeai';
export interface TargetRow {
  name: string;
  src: TargetSrc;
  /** rank / score / eligible / fail reasons of the scan (null: the scan does not know the symbol) */
  rank: number | null;
  score: number | null;
  eligible: boolean | null;
  fail: string;
  /** the methods whose list holds it */
  in: TradeStrategy[];
  /** the methods whose always-include list holds it */
  included: TradeStrategy[];
}
export interface TargetsComposition {
  /** [2026-11-30] how it was composed (absent = an older server: 'ranking') */
  mode?: 'split' | 'ranking' | 'unified';
  /** [2026-12-24] unified: the Edge AI selection codes taken, how many places each side filled from the scan ranking, why
   *  (Edge AI file missing / made from other picks / empty, ranking ran out) */
  edge_ai?: string[];
  fill?: { rule: number; edge: number };
  unified_warn?: string[];
  unified_sizes?: { rule: number; edge: number };
  /** [2026-12-22] VWAP / VRM codes cut from their lists: past the 40 tick slots (no 60-tick bars) */
  tick_cut?: Partial<Record<string, string[]>>;
  /** [2026-11-30] split was asked for but the scan job's selection files are missing - the ranking was used, and why */
  mode_fallback?: string;
  /** [2026-12-01] split: a selection list that came out empty, "method: status" (g060 status: model_failed / none_passed / ...) */
  split_warn?: string[];
  /** [2026-12-01] split: rule / VWAP targets past the tick slots (always-includes pushed them) - they get no ticks, cannot buy */
  tick_short?: string[];
  /** [2026-12-01] split: VWAP targets added on the tick slots a short rule list left (rule + VWAP stays within split rule + vwap) */
  vwap_fill?: number;
  /** [2026-12-24] ranking: the VWAP tick cost filter (r001 VWAP_SELECT_MAX_TICK_PCT %, 0 = off), the VWAP codes it took out, the
   *  next ranked codes under it that took their freed tick slots (src 'vwap') */
  vwap_tick_max?: number;
  vwap_tick_over?: string[];
  vwap_tick_fill?: string[];
  split_sizes?: Record<TradeStrategy, number>;
  /** [2026-11-30] split: the full selection lists (up to 50) - AutoBotHtsH's watchlist tabs */
  tabs?: { select: { code: string; name: string }[]; vwap: { code: string; name: string }[]; edge: { code: string; name: string }[] };
  vwap_extra?: string[];
  a: string[];
  rule_extra: string[];
  edge_extra: string[];
  lists: Record<TradeStrategy, string[]>;
  watch: { code: string; name: string }[];
  rows: Record<string, TargetRow>;
  tick_cap: number;
  /** watched symbols past the tick collector's limit: no tick feed (the rule trade and the VWAP trade cannot buy them) */
  no_tick: string[];
  /** [2026-12-21] the reserve symbols of each method (watched after the targets, not bought - the 09:30 re-evaluation may swap
   *  them in); missing on an older server */
  reserve?: Partial<Record<TradeStrategy, string[]>>;
  dropped: string[];
  sizes: { rule: number; edge: number };
  /** extras the ranking could not supply (split: symbols a selection list was short of, per method) */
  short: Partial<Record<TradeStrategy, number>>;
  /** always-excluded codes that the composition would have listed */
  excluded: Record<TradeStrategy, string[]>;
  scan_file?: string | null;
  fund_filter?: boolean;
  /** fingerprint of the lists + the watch order: sent back with `apply` so what is stored is what was shown */
  digest?: string;
}
/** [2026-12-21] (user: 방식별 구성 적용) r016 targets_method_plan */
export interface TargetsMethodPlan {
  ok: boolean;
  error?: string;
  method?: TradeStrategy;
  /** the methods whose lists are stored ('vwap' takes 'vrm' along when the VRM list follows VWAP) */
  write?: string[];
  lists?: Partial<Record<TradeStrategy | 'vrm', string[]>>;
  watch?: { code: string; name: string }[];
  reserve?: Partial<Record<TradeStrategy, string[]>>;
  tick_short?: string[];
  /** targets of the other methods with a tick slot now that lose it with this plan */
  tick_lost?: string[];
  tick_cap?: number;
  /** codes of the method's new list that another method's stored list also has */
  overlap?: Partial<Record<TradeStrategy, string[]>>;
  watch_now?: number;
  digest?: string;
  /** `targets get --method`: the plan is what is stored now (lists, r004 order, reserves) */
  applied?: boolean;
}

export interface TargetsDoc {
  ok: boolean;
  error?: string;
  /** scan date the composition was made from */
  date?: string | null;
  config: TargetsConfig;
  /** 'missing' = no config stored yet (defaults), 'broken' = the file cannot be read */
  config_state: 'missing' | 'ok' | 'broken';
  composition?: TargetsComposition;
  /** the three lists stored now (what r003 uses after its next start) */
  stored: Record<TradeStrategy, string[]>;
  watch_now: string[];
  tick_cap: number;
  /** watched symbols r003 polls at a time (the rest wait and rotate in); 0 = not told */
  active_size?: number;
  applied?: boolean;
  for_trading_day?: string | null;
  /** [2026-12-21] `targets get / apply --method`: what one method's apply stores (the others' stored lists stay) */
  method_plan?: TargetsMethodPlan;
  /** [2026-12-21] apply --method: the method applied and the lists it stored */
  method?: TradeStrategy;
  written?: string[];
}
// [2026-12-24] (agy P3) ranking 'vwap' = a code the VWAP tick cost filter filled in (r031 vwap_tick_fill), not a selection
export const TARGET_SRC_KO: Record<TargetSrc, string> = { A: 'A (선별)', rule: '순위 추가 (규칙)', edge: '순위 추가 (Edge)', vwap: '순위 추가 (VWAP 호가 상한 안)', manual: '수동 포함', reserve: '예비 (09:30 재평가)', edgeai: 'Edge AI 선별' };
/** [2026-12-24] the source label in a unified composition */
export const TARGET_SRC_UNIFIED_KO: Record<TargetSrc, string> = { A: '데이터작업 선별', rule: '순위 채움 (선별 부족)', edge: '순위 채움 (Edge AI 부족)', vwap: '순위 추가', manual: '수동 포함', reserve: '예비', edgeai: 'Edge AI 선별' };
/** [2026-11-30] the source label of a row: in a split composition the lists are selections of their own */
export const targetSrcKo = (src: TargetSrc, split: boolean): string =>
  split ? ({ A: 'Select (선별)', rule: 'Select (선별)', edge: 'EdgeAI 선별', vwap: 'VWAP 선별', manual: '수동 포함', reserve: '예비 (09:30 재평가)', edgeai: 'EdgeAI 선별' } as Record<TargetSrc, string>)[src] : TARGET_SRC_KO[src];

/** the composed list of a method equals what is stored for it (order ignored) */
export function targetsApplied(doc: TargetsDoc | null | undefined, m: TradeStrategy): boolean | null {
  const c = doc?.composition;
  if (!doc || !c) return null;
  const a = [...c.lists[m]].sort().join(',');
  const b = [...(doc.stored[m] || [])].sort().join(',');
  return a === b;
}

/** [2026-12-21] (Codex High) the composed VRM list equals the stored VRM_TARGET_CODES (order ignored). Only when the bot sends
 *  both (older bots have no VRM list: true = not part of the check) - a VRM-only change keeps the apply button on */
export function vrmApplied(doc: TargetsDoc | null | undefined): boolean | null {
  const c = doc?.composition;
  if (!doc || !c) return null;
  const composed = (c.lists as Record<string, string[] | undefined>).vrm;
  const stored = (doc.stored as Record<string, string[] | undefined>).vrm;
  if (!Array.isArray(composed) || !Array.isArray(stored)) return true;
  return [...composed].sort().join(',') === [...stored].sort().join(',');
}
